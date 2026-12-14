"""Stage 4 编辑点评：LLM 生成 → JSON 解析 → 客观性校验。

校验是「硬闸门」，任何一条不满足都拒收对应 fact（必要时整条点评拒收）：

1. facts 必须带 ``evidence_ids``，且 ID 必须是该事件可引用的证据条目；
2. fact 中出现的阿拉伯数字/百分比必须能在证据正文里逐字找到（版本号、金额、日期同规则）；
3. fact 中不得出现禁用营销词；
4. 观点字段（why_matters/impact/...）若含禁用词会被清洗，但不会被当成事实；
5. counterpoint 为空时补「暂无公开反方信息」，避免点评单边化。

证据来源：
- 默认 ``item_evidence=None``：语料 = ``representative_title + summary``，证据 ID = ``item_ids``
  （为空回退 ``event_id``）；
- 传入 ``item_evidence``（item_id -> 正文）：语料 = 对应条目正文，证据 ID 必须同时属于
  ``event.item_ids`` 且存在于 ``item_evidence``。
"""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from ai_news_podcast.business.contracts import Commentary, Event, Fact, ShortlistEntry

from .config import DEFAULT_CONFIG_PATH, EditorialConfig, LLMCall, load_config
from .factcheck import extract_numbers, number_in_text
from .prompts import build_commentary_prompt
from .quality import find_banned_words
from .verified_facts import verified_facts_for_event

logger = logging.getLogger(__name__)

COUNTERPOINT_FALLBACK = "暂无公开反方信息"


class EditorialValidationError(ValueError):
    """LLM 输出不满足 Stage 4 的格式/客观性约束。"""


def extract_json_object(text: str) -> dict[str, Any]:
    """从模型输出里提取第一个 JSON 对象（容忍代码块围栏与前后解释）。"""
    clean = (text or "").strip()
    if clean.startswith("```"):
        clean = re.sub(r"^```[A-Za-z0-9_-]*\s*", "", clean)
        clean = re.sub(r"\s*```\s*$", "", clean)
    try:
        loaded = json.loads(clean)
    except json.JSONDecodeError:
        loaded = None
    if isinstance(loaded, dict):
        return loaded
    decoder = json.JSONDecoder()
    for match in re.finditer(r"\{", clean):
        try:
            candidate, _ = decoder.raw_decode(clean[match.start() :])
        except json.JSONDecodeError:
            continue
        if isinstance(candidate, dict):
            return candidate
    raise EditorialValidationError("LLM 输出中找不到合法 JSON 对象")


def sanitize_text(text: str, banned: Sequence[str]) -> str:
    """移除观点文本中的禁用营销词，避免它们进入播客文稿。"""
    clean = str(text or "")
    for word in banned:
        if word:
            clean = clean.replace(word, "")
    return re.sub(r"[ \t]{2,}", " ", clean).strip()


def _event_evidence_ids(event: Event) -> list[str]:
    ids = [str(item_id) for item_id in event.item_ids if item_id]
    return ids or [str(event.event_id)]


def resolve_evidence(
    event: Event,
    item_evidence: Mapping[str, str] | None = None,
) -> tuple[list[str], str, dict[str, str]]:
    """解析某事件可引用的证据 ID、用于数字核对的语料、以及 prompt 用正文片段。

    返回 ``(allowed_ids, corpus_text, snippets)``。
    """
    title_summary = f"{event.representative_title}\n{event.summary}".strip()
    if item_evidence is None:
        return _event_evidence_ids(event), title_summary, {}

    item_ids = [str(item_id) for item_id in event.item_ids if item_id]
    allowed = [item_id for item_id in item_ids if item_id in item_evidence]
    if not allowed and not item_ids and str(event.event_id) in item_evidence:
        allowed = [str(event.event_id)]
    if not allowed:
        logger.warning(
            "事件 %s 在 item_evidence 中没有可引用的证据正文，点评 facts 将被拒收",
            event.event_id,
        )
        return [], title_summary, {}
    snippets = {item_id: str(item_evidence[item_id]) for item_id in allowed}
    corpus = "\n\n".join(snippets.values()).strip() or title_summary
    return allowed, corpus, snippets


def _clean_sources(raw: Any) -> list[dict[str, Any]]:
    if not isinstance(raw, list):
        return []
    sources: list[dict[str, Any]] = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        label = str(item.get("label") or "").strip()
        link = str(item.get("link") or "").strip()
        if not label and not link:
            continue
        sources.append(
            {"label": label, "link": link, "official": bool(item.get("official", False))}
        )
    return sources


def _sources_from_evidence(
    event: Event, item_sources: Mapping[str, Mapping[str, Any]] | None
) -> list[dict[str, Any]]:
    """用采集到的 item 元数据构造出处列表（LLM 未给 sources 时兜底）。

    只取该事件自己 item_ids 的条目，按出现顺序去重链接。
    """
    if not item_sources:
        return []
    sources: list[dict[str, Any]] = []
    seen: set[str] = set()
    for item_id in event.item_ids:
        meta = item_sources.get(str(item_id))
        if not meta:
            continue
        link = str(meta.get("link") or "").strip()
        if not link or link in seen:
            continue
        seen.add(link)
        sources.append(
            {
                "label": str(meta.get("label") or ""),
                "link": link,
                "official": bool(meta.get("official")),
            }
        )
    return sources


def _effective_independent_sources(
    event: Event, item_sources: Mapping[str, Mapping[str, Any]] | None
) -> int:
    """有效独立来源数：同标题转载只算一个。

    `event.independent_sources` 按来源计，会把「量子位/雷峰网转载同一篇通稿」
    算成 2 个独立来源，让日报误以为有交叉印证。这里按标题去重得到真实值；
    拿不到标题时退回原值（不凭空降低）。
    """
    base = int(event.independent_sources or 0)
    if not item_sources or base <= 1:
        return base
    titles: set[str] = set()
    seen_any = False
    for item_id in event.item_ids:
        meta = item_sources.get(str(item_id))
        title = str((meta or {}).get("title") or "").strip().lower()
        if not title:
            continue
        seen_any = True
        titles.add(title)
    if not seen_any:
        return base
    return max(1, min(base, len(titles)))


def _merge_sources(
    from_llm: list[dict[str, Any]], from_meta: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """合并 LLM 出处与采集元数据出处。

    LLM 常给出空 link（只有 label），这种情况下用元数据补 URL；按 link 去重，
    LLM 已有的条目优先。
    """
    merged: list[dict[str, Any]] = []
    seen: set[str] = set()
    for source in from_llm:
        link = str(source.get("link") or "").strip()
        if not link:
            continue
        seen.add(link)
        merged.append(source)
    for source in from_meta:
        link = str(source.get("link") or "").strip()
        if not link or link in seen:
            continue
        seen.add(link)
        merged.append(source)
    # LLM 只给了 label 时，把它的 label 套到同序号的元数据条目上
    labels_only = [
        str(s.get("label") or "") for s in from_llm if not str(s.get("link") or "").strip()
    ]
    for index, label in enumerate(labels_only):
        if index < len(merged) and label and not merged[index].get("label"):
            merged[index]["label"] = label
    return merged


def _parse_fact(
    raw: Any,
    event: Event,
    allowed_ids: Sequence[str],
    corpus: str,
    banned: Sequence[str],
    *,
    effective_sources: int | None = None,
) -> Fact | None:
    """解析并校验单条 fact；不满足客观性要求时返回 None 并记日志。"""
    if not isinstance(raw, dict):
        logger.warning("事件 %s 的 fact 不是对象，已丢弃", event.event_id)
        return None
    text = str(raw.get("text") or "").strip()
    if not text:
        logger.warning("事件 %s 存在空 fact，已丢弃", event.event_id)
        return None

    banned_hits = find_banned_words(text, banned)
    if banned_hits:
        logger.warning(
            "事件 %s 的 fact 含禁用词 %s，已拒收：%s", event.event_id, banned_hits, text[:60]
        )
        return None

    raw_ids = raw.get("evidence_ids")
    if isinstance(raw_ids, str):
        raw_ids = [raw_ids]
    if not isinstance(raw_ids, list):
        raw_ids = []
    valid_ids: list[str] = []
    for raw_id in raw_ids:
        candidate_id = str(raw_id)
        if candidate_id in allowed_ids and candidate_id not in valid_ids:
            valid_ids.append(candidate_id)
    if not valid_ids:
        logger.warning(
            "事件 %s 的 fact 缺少有效 evidence_ids（允许：%s），已拒收：%s",
            event.event_id,
            allowed_ids,
            text[:60],
        )
        return None

    missing = [number for number in extract_numbers(text) if not number_in_text(number, corpus)]
    if missing:
        logger.warning(
            "事件 %s 的 fact 中数字 %s 在证据文本中找不到，已拒收：%s",
            event.event_id,
            missing,
            text[:60],
        )
        return None

    independent = event.independent_sources if effective_sources is None else effective_sources
    single_source = bool(raw.get("single_source", False)) or independent <= 1
    return Fact(text=text, evidence_ids=valid_ids, single_source=single_source)


def parse_commentary(
    payload: Mapping[str, Any],
    event: Event,
    *,
    config: EditorialConfig,
    item_evidence: Mapping[str, str] | None = None,
    item_sources: Mapping[str, Mapping[str, Any]] | None = None,
) -> Commentary:
    """把 LLM 返回的 JSON 映射校验并转换为 ``Commentary``（S4 日报正文）。

    校验失败（无合法 facts / 结构错误）抛 ``EditorialValidationError``；
    单条 fact 不合格只会被丢弃。
    """
    if not isinstance(payload, Mapping):
        raise EditorialValidationError("点评 JSON 顶层必须是对象")

    allowed_ids, corpus, _ = resolve_evidence(event, item_evidence)
    effective_sources = _effective_independent_sources(event, item_sources)
    logger.debug("事件 %s 可引用证据 %s", event.event_id, allowed_ids)

    raw_facts = payload.get("facts")
    if not isinstance(raw_facts, list):
        raise EditorialValidationError("点评缺少 facts 数组")
    facts = [
        fact
        for raw in raw_facts
        if (
            fact := _parse_fact(
                raw,
                event,
                allowed_ids,
                corpus,
                config.banned_words,
                effective_sources=effective_sources,
            )
        )
        is not None
    ]
    if not facts:
        raise EditorialValidationError(f"事件 {event.event_id} 没有通过客观性校验的 facts")

    headline = sanitize_text(
        str(payload.get("headline") or event.representative_title), config.banned_words
    )
    if not headline:
        headline = event.representative_title
    counterpoint = (
        sanitize_text(str(payload.get("counterpoint") or ""), config.banned_words)
        or COUNTERPOINT_FALLBACK
    )
    event_id = str(payload.get("event_id") or event.event_id)
    if event_id != event.event_id:
        logger.warning("点评 event_id=%s 与事件 %s 不一致，已按事件修正", event_id, event.event_id)

    return Commentary(
        event_id=event.event_id,
        headline=headline,
        one_liner=sanitize_text(str(payload.get("one_liner") or ""), config.banned_words),
        facts=facts,
        why_matters=sanitize_text(str(payload.get("why_matters") or ""), config.banned_words),
        background=sanitize_text(str(payload.get("background") or ""), config.banned_words),
        impact=sanitize_text(str(payload.get("impact") or ""), config.banned_words),
        counterpoint=counterpoint,
        uncertainty=sanitize_text(str(payload.get("uncertainty") or ""), config.banned_words),
        sources=_merge_sources(
            _clean_sources(payload.get("sources")),
            _sources_from_evidence(event, item_sources),
        ),
    )


def build_commentaries(
    shortlist: Sequence[ShortlistEntry],
    events: Sequence[Event],
    llm_call: LLMCall,
    *,
    item_evidence: Mapping[str, str] | None = None,
    item_sources: Mapping[str, Mapping[str, Any]] | None = None,
    config_path: str | Path = DEFAULT_CONFIG_PATH,
    verified_by_item: Mapping[str, list[str]] | None = None,
    timeline_by_event: Mapping[str, list[str]] | None = None,
) -> list[Commentary]:
    """为精排 shortlist 的前 ``report_top_n`` 条事件生成日报正文。

    - ``shortlist`` 的顺序即 rank，不再重排；同一 event 只处理一次；
    - 单条事件失败（event 缺失 / LLM 异常 / 客观性校验不过）记日志后跳过，
      不阻断其余事件；
    - ``item_evidence`` 可选：item_id -> 正文，用于数字核对与 prompt 证据片段；
    - ``verified_by_item`` 可选：item_id -> Stage 2.5 A 档事实。只有
      ``config.inject_verified_facts`` 为真时才真正注入（默认关闭）。
    """
    config = load_config(config_path)
    event_by_id = {str(event.event_id): event for event in events}
    selected: list[ShortlistEntry] = []
    seen: set[str] = set()
    for entry in shortlist:
        event_id = str(entry.event_id)
        if event_id in seen:
            continue
        seen.add(event_id)
        if event_id not in event_by_id:
            logger.warning("shortlist 中的事件 %s 不在 events 里，跳过点评", event_id)
            continue
        selected.append(entry)
        if len(selected) >= config.report_top_n:
            break

    commentaries: list[Commentary] = []
    for entry in selected:
        event = event_by_id[str(entry.event_id)]
        allowed_ids, _, snippets = resolve_evidence(event, item_evidence)
        prompt = build_commentary_prompt(
            entry,
            event,
            config=config,
            evidence_ids=allowed_ids,
            evidence_snippets=snippets,
            verified_facts=(
                verified_facts_for_event(event.item_ids, verified_by_item)
                if verified_by_item and config.inject_verified_facts
                else None
            ),
            timeline=(
                (timeline_by_event or {}).get(event.event_id) if config.inject_timeline else None
            ),
        )
        try:
            raw_output = llm_call(prompt)
        except Exception:
            logger.exception("事件 %s 点评 LLM 调用失败，已跳过", event.event_id)
            continue
        try:
            payload = extract_json_object(raw_output)
            commentary = parse_commentary(
                payload,
                event,
                config=config,
                item_evidence=item_evidence,
                item_sources=item_sources,
            )
        except EditorialValidationError as exc:
            logger.warning("事件 %s 点评未通过校验，已跳过：%s", event.event_id, exc)
            continue
        logger.info("事件 %s 点评完成：%s", event.event_id, commentary.headline)
        commentaries.append(commentary)

    # 逐条跳过只有单行 warning，运维在 GHA 日志里翻不到；补一条汇总，
    # 让「日报本应 %d 条、实际 %d 条」这件事在上层一眼可见。
    # 注意：跳过是刻意的质量闸门（客观性校验/LLM 失败），**不要**用后面的候选补位——
    # 补位等于绕过闸门，把没过校验的内容顶上日报。
    skipped = len(selected) - len(commentaries)
    if skipped > 0:
        logger.warning(
            "S4 日报：目标 %d 条，实际产出 %d 条，跳过 %d 条（校验未过或 LLM 失败，详见上方日志）",
            len(selected),
            len(commentaries),
            skipped,
        )
    return commentaries
