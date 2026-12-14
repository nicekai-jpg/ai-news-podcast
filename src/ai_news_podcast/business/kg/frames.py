"""LLM 事件框架抽取：schema 约束 + 引文回查 + 双采样一致性。

与 V2 事实卡（`fill.py` / `grade.py`）的区别：

- 以**事件**为单位一次抽完该事件的全部断言，不以句子为单位逐句抽；
- 关系限定在受控 21 类，实体类型有白名单，越界直接丢；
- 每条断言必须给出原文连续片段，回查不到就丢——不降档、不猜补。

本模块不联网、不读环境变量：LLM 通过 `generate` 回调注入，便于离线测试与
在脚本层复用 `pipeline.llm_client_service.call_llm`（避免跨层 import）。
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from typing import Any

from ai_news_podcast.business.kg.relations import CANONICAL_LABELS
from ai_news_podcast.business.kg.schema import EventSchema, load_schemas

Generate = Callable[[str], str | None]

ENTITY_TYPES = (
    "company",
    "person",
    "org",
    "product",
    "tech",
    "government",
    "location",
    "event",
    "other",
)

MIN_QUOTE_CHARS = 8
MAX_NAME_CHARS = 60
MAX_CLAIMS_PER_EVENT = 8
MAX_EVIDENCE_ITEMS = 3
MAX_CHARS_PER_ITEM = 3000
TITLE_ONLY = "evidence_from_title"

# 丢掉的原因码，报表按它归因（不要静默丢）
DROP_REASONS = (
    "bad_json",
    "missing_field",
    "unknown_claim_type",
    "bad_entity_type",
    "quote_too_short",
    "quote_not_found",
    TITLE_ONLY,
    "bad_name",
    "polarity_mismatch",
)

# 引文里出现否定线索，但模型标成 positive：这是「把禁止说成支持」的高危错误
NEGATION_CUES = re.compile(
    r"(不能|不会|不再|不予|不得|禁止|拒绝|取消|否认|无法|尚未|没有|can't|cannot|won't|no longer|\bnot\b)"
)


@dataclass
class FrameClaim:
    """一条事件断言：主体—关系—宾语 + 原文引证。"""

    claim_id: str
    date: str
    event_id: str
    claim_type: str
    subject_name: str
    subject_type: str
    predicate: str
    object_name: str
    object_type: str
    quote: str
    item_id: str
    start: int
    end: int
    confidence: float
    samples: int
    amount: str = ""
    event_time: str = ""
    polarity: str = "positive"
    scope: str = "body"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class FrameEventResult:
    """一个事件的抽取结果与过程统计。"""

    event_id: str
    claims: list[FrameClaim] = field(default_factory=list)
    calls: int = 0
    samples: int = 0
    drops: Counter[str] = field(default_factory=Counter)

    def to_dict(self) -> dict[str, Any]:
        return {
            "event_id": self.event_id,
            "claims": [c.to_dict() for c in self.claims],
            "calls": self.calls,
            "samples": self.samples,
            "drops": dict(self.drops),
        }


def claim_key(claim_type: str, subject: str, obj: str) -> str:
    """跨采样对齐用的键：类型 + 主体 + 宾语（去空白、忽略大小写）。"""
    return "|".join([claim_type, _slug(subject), _slug(obj)])


def _slug(text: str) -> str:
    return re.sub(r"[\s\u3000]+", "", str(text or "")).lower()


def _strip_code_fence(raw: str) -> str:
    text = raw.strip()
    if not text.startswith("```"):
        return text
    text = re.sub(r"^```[a-zA-Z]*\s*", "", text)
    return re.sub(r"\s*```$", "", text).strip()


def parse_claims_json(raw: str | None) -> list[dict[str, Any]] | None:
    """从模型输出里取 JSON 数组；兼容代码围栏、前后废话、{"claims": [...]}。

    返回 None 表示**解析失败**（调用方记 bad_json），返回 [] 表示模型明确说没有。
    """
    if not raw:
        return None
    text = _strip_code_fence(raw)
    start = text.find("[")
    end = text.rfind("]")
    if start >= 0 and end > start:
        try:
            data = json.loads(text[start : end + 1])
        except json.JSONDecodeError:
            data = None
        if isinstance(data, list):
            return [row for row in data if isinstance(row, dict)]
    try:
        obj = json.loads(text)
    except json.JSONDecodeError:
        return None
    if isinstance(obj, dict) and isinstance(obj.get("claims"), list):
        return [row for row in obj["claims"] if isinstance(row, dict)]
    if isinstance(obj, dict) and not obj:
        return []
    return None


def locate_quote(text: str, quote: str) -> tuple[int, int] | None:
    """在原文中定位引文，返回 [start, end)；先用原文精确匹配，再去空白匹配。"""
    q = (quote or "").strip()
    if len(q) < MIN_QUOTE_CHARS:
        return None
    pos = text.find(q)
    if pos >= 0:
        return pos, pos + len(q)
    # 原文常有换行/全角空格，模型复述时会规整掉：按「去空白」比较，用索引表映射回原文
    index_map: list[int] = []
    chars: list[str] = []
    for i, ch in enumerate(text):
        if ch.isspace():
            continue
        index_map.append(i)
        chars.append(ch)
    compact = "".join(chars)
    qc = "".join(ch for ch in q if not ch.isspace())
    if len(qc) < MIN_QUOTE_CHARS:
        return None
    found = compact.find(qc)
    if found < 0:
        return None
    start = index_map[found]
    end = index_map[found + len(qc) - 1] + 1
    return start, end


def _clean_name(value: Any) -> str:
    name = re.sub(r"\s+", " ", str(value or "")).strip(" \t\r\n，。、；：:;,")
    if not name or len(name) > MAX_NAME_CHARS:
        return ""
    if not re.search(r"[\w\u4e00-\u9fff]", name):
        return ""
    return name


def validate_claim(  # noqa: PLR0911
    raw: dict[str, Any],
    *,
    date: str,
    event_id: str,
    evidence: dict[str, tuple[str, str]],
    title: str,
    schemas: dict[str, EventSchema],
) -> tuple[FrameClaim | None, str]:
    """校验一条原始断言；不合法返回 (None, 原因码)。"""
    claim_type = str(raw.get("type") or "").strip()
    if claim_type not in schemas:
        return None, "unknown_claim_type"
    subject = _clean_name(raw.get("subject"))
    obj = _clean_name(raw.get("object"))
    quote = str(raw.get("quote") or "").strip()
    source = str(raw.get("source") or "").strip().upper()
    if not subject or not obj or not quote or not source:
        return None, "missing_field"
    subject_type = str(raw.get("subject_type") or "other").strip().lower()
    object_type = str(raw.get("object_type") or "other").strip().lower()
    if subject_type not in ENTITY_TYPES or object_type not in ENTITY_TYPES:
        return None, "bad_entity_type"
    if len(quote) < MIN_QUOTE_CHARS:
        return None, "quote_too_short"
    if source not in evidence:
        return None, "missing_field"
    item_id, text = evidence[source]
    if title and _slug(quote) == _slug(title):
        return None, TITLE_ONLY
    span = locate_quote(text, quote)
    if span is None:
        # 只在标题里出现、正文找不到 → 标题党，不算可核验事实
        if title and locate_quote(title, quote) is not None:
            return None, TITLE_ONLY
        return None, "quote_not_found"
    polarity = str(raw.get("polarity") or "positive").strip().lower()
    if polarity not in ("positive", "negative"):
        polarity = "positive"
    if polarity == "positive" and NEGATION_CUES.search(quote):
        return None, "polarity_mismatch"
    amount = str(raw.get("amount") or "").strip()
    if amount and amount not in quote:
        amount = ""  # 金额对不上引文就不带金额，但断言本身还有救
    start, end = span
    claim = FrameClaim(
        claim_id=_claim_id(date, event_id, claim_type, subject, obj),
        date=date,
        event_id=event_id,
        claim_type=claim_type,
        subject_name=subject,
        subject_type=subject_type,
        predicate=str(raw.get("predicate") or CANONICAL_LABELS.get(claim_type, claim_type))[:40],
        object_name=obj,
        object_type=object_type,
        quote=text[start:end],
        item_id=item_id,
        start=start,
        end=end,
        confidence=1.0,
        samples=1,
        amount=amount,
        event_time=str(raw.get("event_time") or "")[:40],
        polarity=polarity,
    )
    return claim, ""


def _claim_id(date: str, event_id: str, claim_type: str, subject: str, obj: str) -> str:
    raw = "|".join([date, event_id, claim_type, _slug(subject), _slug(obj)])
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:12]


def build_prompt(
    *,
    title: str,
    summary: str,
    evidence: dict[str, tuple[str, str]],
    schemas: dict[str, EventSchema],
) -> str:
    """构造抽取 prompt：本体清单 + 证据编号 + 硬约束。"""
    ontology = "\n".join(f"- {key}（{CANONICAL_LABELS.get(key, key)}）" for key in schemas)
    blocks = []
    for tag, (_item_id, text) in evidence.items():
        blocks.append(f"[{tag}] {text}")
    body = "\n\n".join(blocks)
    return f"""你是新闻事实抽取器。下面是一个新闻事件的多条报道，请抽出「可核验的事件断言」。

## 事件标题
{title}

## 事件摘要
{summary or "（无）"}

## 报道原文（每条带编号）
{body}

## 规则
1. 只抽文中明确陈述的事实。预测、传闻、假设、他人未证实的引述，一律不抽。
2. 每条断言必须逐字引用原文中连续的一段话作为 quote，不得改写、不得拼接、不得跨段。
3. type 只能从下面 21 类里选，不得自造：
{ontology}
4. subject_type / object_type 只能是：company, person, org, product, tech, government, location, event, other。
5. polarity 只能是 positive 或 negative。原文是否定/禁止/取消（如「不支持」「禁止上传」「can't」）时填 negative。
6. 同一事实只输出一次；quote 尽量短，但必须同时包含主语、谓语和宾语。
7. source 填这条引文所在的证据编号（S1/S2/S3）。
8. 最多 8 条。抽不到就输出 []。

## 输出
只输出 JSON 数组，不要解释、不要 Markdown。格式：
[{{"type":"release","subject":"OpenAI","subject_type":"company","predicate":"发布","object":"GPT-5.2","object_type":"product","amount":"","event_time":"","polarity":"positive","quote":"原文里的一句话","source":"S1"}}]"""


def _pick_evidence(
    event: dict[str, Any],
    items_by_id: dict[str, dict[str, Any]],
    *,
    max_items: int = MAX_EVIDENCE_ITEMS,
    max_chars: int = MAX_CHARS_PER_ITEM,
) -> dict[str, tuple[str, str]]:
    """取该事件下最长的几篇正文做证据，返回 {S1: (item_id, text)}。"""
    rows = [items_by_id[i] for i in event.get("item_ids", []) if i in items_by_id]
    rows.sort(key=lambda r: len(str(r.get("full_text") or r.get("summary") or "")), reverse=True)
    evidence: dict[str, tuple[str, str]] = {}
    for idx, row in enumerate(rows[:max_items], start=1):
        text = str(row.get("full_text") or row.get("summary") or "")
        if len(text) < MIN_QUOTE_CHARS:
            continue
        evidence[f"S{idx}"] = (str(row.get("item_id") or ""), text[:max_chars])
    return evidence


def extract_event_frames(
    event: dict[str, Any],
    items_by_id: dict[str, dict[str, Any]],
    generate: Generate,
    *,
    date: str,
    schemas: dict[str, EventSchema] | None = None,
    samples: int = 2,
    temperature_hint: float = 0.7,
) -> FrameEventResult:
    """对单个事件跑 N 次采样，按「类型+主体+宾语」对齐，输出带置信度的断言。"""
    schema_map = schemas if schemas is not None else load_schemas()
    title = str(event.get("representative_title") or "")
    summary = str(event.get("summary") or "")
    evidence = _pick_evidence(event, items_by_id)
    result = FrameEventResult(event_id=str(event.get("event_id") or ""), samples=samples)
    if not evidence or samples <= 0:
        return result
    prompt = build_prompt(title=title, summary=summary, evidence=evidence, schemas=schema_map)
    seen: dict[str, list[FrameClaim]] = {}
    for _ in range(samples):
        raw = generate(prompt)
        result.calls += 1
        parsed = parse_claims_json(raw)
        if parsed is None:
            result.drops["bad_json"] += 1
            continue
        # 单次采样内先去重，避免同一事实重复投票把置信度刷上去
        per_sample: dict[str, FrameClaim] = {}
        for row in parsed[:MAX_CLAIMS_PER_EVENT]:
            claim, reason = validate_claim(
                row,
                date=date,
                event_id=result.event_id,
                evidence=evidence,
                title=title,
                schemas=schema_map,
            )
            if claim is None:
                result.drops[reason] += 1
                continue
            per_sample.setdefault(
                claim_key(claim.claim_type, claim.subject_name, claim.object_name), claim
            )
        for key, claim in per_sample.items():
            seen.setdefault(key, []).append(claim)
    for claims in seen.values():
        winner = claims[0]
        winner.samples = len(claims)
        winner.confidence = round(len(claims) / samples, 2)
        result.claims.append(winner)
    result.claims.sort(key=lambda c: (-c.confidence, c.claim_type, c.subject_name))
    return result


def select_top_events(events: list[dict[str, Any]], limit: int = 15) -> list[dict[str, Any]]:
    """挑「值得深抽」的事件：AI 相关优先，其次多源、证据分高。

    这是 Stage 3 排序的**代理**（不跑 LLM 精排），只用于离线实验；实验报告里必须写明。
    """

    def score(event: dict[str, Any]) -> tuple[int, int, float, str]:
        labels = event.get("labels") or {}
        ai = str(labels.get("ai_relevance") or "unknown")
        ai_rank = {"core": 3, "adjacent": 2, "unknown": 1, "none": 0}.get(ai, 1)
        return (
            ai_rank,
            int(event.get("source_count") or 0),
            float(event.get("evidence_score") or 0.0),
            str(event.get("event_id") or ""),
        )

    ranked = sorted(events, key=score, reverse=True)
    picked: list[dict[str, Any]] = []
    seen_continuity: set[str] = set()
    for event in ranked:
        if score(event)[0] == 0:  # ai_relevance=none 不抽
            continue
        continuity = str(event.get("continuity_id") or "")
        if continuity and continuity in seen_continuity:
            continue
        seen_continuity.add(continuity)
        picked.append(event)
        if len(picked) >= limit:
            break
    return picked


__all__ = [
    "DROP_REASONS",
    "ENTITY_TYPES",
    "MAX_CLAIMS_PER_EVENT",
    "TITLE_ONLY",
    "FrameClaim",
    "FrameEventResult",
    "build_prompt",
    "claim_key",
    "extract_event_frames",
    "locate_quote",
    "parse_claims_json",
    "select_top_events",
    "validate_claim",
]
