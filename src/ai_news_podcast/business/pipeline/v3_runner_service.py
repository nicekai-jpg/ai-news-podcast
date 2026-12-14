"""Stage 1–5 新流水线编排（v3）。

旧版 ``runner_service.run_pipeline`` 保持不变；本模块只负责：
- 按约定路径串联 Stage 1→4，读写 artifact / JSON；
- 把“已选中事件”写入跨日覆盖账本；
- 通过注入的 ``llm_call`` / ``llm_judge`` 与 LLM 解耦，便于测试与灰度。

阶段产物：
    data/raw/raw-{date}.json.gz
    data/ocean/{date}/events.json|items.json|continuity.json
    data/kg/{date}/kg.json
    data/selection/{date}/shortlist.json
    data/editorial/{date}/commentary.json
    site/episodes/{date}.txt
"""

from __future__ import annotations

import asyncio
import dataclasses
import json
import logging
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from ai_news_podcast.business.contracts import Commentary, Event, ShortlistEntry, utc_now_iso

logger = logging.getLogger(__name__)

DEFAULT_DATA_DIR = Path("data")
DEFAULT_CONFIG_DIR = Path("config")

LLMCall = Callable[[str], str]
LLMJudge = Callable[[list[Event]], dict[str, dict[str, Any]]]
LLMCallFactory = Callable[[str], LLMCall]


@dataclass
class V3RunResult:
    """一次 v3 流水线运行的产物路径。"""

    date: str
    raw_path: Path
    ocean_dir: Path
    events_path: Path
    shortlist_path: Path
    commentary_path: Path  # S4 日报 JSON（保留旧字段名，内容为 report.json）
    report_path: Path | None = None
    report_review_path: Path | None = None
    podcast_review_path: Path | None = None
    script_path: Path | None = None
    brief_path: Path | None = None


def _read_json(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _write_json(path: Path, data: Any) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def load_item_evidence(ocean_dir: Path) -> dict[str, str]:
    """读取 items.json，构造 item_id -> 正文（供 S4 日报/S6 文稿的事实底稿）。"""
    path = Path(ocean_dir) / "items.json"
    if not path.exists():
        return {}
    rows = _read_json(path)
    evidence: dict[str, str] = {}
    for row in rows:
        if not isinstance(row, dict):
            continue
        item_id = str(row.get("item_id") or "")
        if not item_id:
            continue
        evidence[item_id] = str(row.get("full_text") or row.get("summary") or "")
    return evidence


def load_item_sources(ocean_dir: Path) -> dict[str, dict[str, str]]:
    """读取 items.json，构造 item_id -> {label, link, official} 供日报出处使用。

    LLM 常常不填 sources，读者就拿不到原文链接；这里用采集到的 item 元数据
    确定性补齐，不依赖模型。
    """
    path = Path(ocean_dir) / "items.json"
    if not path.exists():
        return {}
    rows = _read_json(path)
    out: dict[str, dict[str, str]] = {}
    for row in rows:
        if not isinstance(row, dict):
            continue
        item_id = str(row.get("item_id") or "")
        link = str(row.get("link") or "").strip()
        if not item_id or not link:
            continue
        category = str(row.get("category") or "")
        out[item_id] = {
            "label": str(row.get("source_label") or row.get("source") or ""),
            "link": link,
            "official": "true" if category in ("official", "research") else "",
            "title": str(row.get("title") or ""),
        }
    return out


def make_llm_call(
    llm_cfg: Any,
    stage: str,
    options: dict[str, Any] | None = None,
) -> LLMCall:
    """用现有 llm_client_service 构造某 Stage 的 prompt→text 调用。

    ``llm_cfg`` 可以是配置 dataclass（支持 ``resolve_model(stage)``）或 dict。
    """
    from ai_news_podcast.business.pipeline.llm_client_service import call_llm

    if dataclasses.is_dataclass(llm_cfg) and not isinstance(llm_cfg, type):
        cfg: dict[str, Any] = dataclasses.asdict(llm_cfg)
        resolver = getattr(llm_cfg, "resolve_model", None)
        if callable(resolver):
            cfg["model"] = resolver(stage)
    else:
        cfg = dict(llm_cfg or {})
        cfg.setdefault("model", cfg.get("model", "MiniMax-M3"))
    if options:
        cfg.update(options)

    def _call(prompt: str) -> str:
        result = call_llm(prompt, cfg)
        if result is None:
            raise RuntimeError(f"LLM 调用失败（stage={stage}）")
        return result

    return _call


def _extract_json_object(text: str) -> dict[str, Any]:
    """从 LLM 输出中提取第一个 JSON 对象；失败返回空 dict。"""
    decoder = json.JSONDecoder()
    for index, char in enumerate(text or ""):
        if char != "{":
            continue
        try:
            value, _ = decoder.raw_decode(text[index:])
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            return value
    return {}


def make_llm_judge(llm_call: LLMCall) -> LLMJudge:
    """构造 Stage 3 的 LLM rubric judge（prompt 来自 recommend.prompts）。"""
    from ai_news_podcast.business.recommend.prompts import build_rubric_prompt

    def judge(events: list[Event]) -> dict[str, dict[str, Any]]:
        if not events:
            return {}
        raw = llm_call(build_rubric_prompt(events))
        data = _extract_json_object(raw)
        result: dict[str, dict[str, Any]] = {}
        for event_id, scores in data.items():
            if isinstance(scores, dict):
                result[str(event_id)] = scores
        return result

    return judge


def _broadcast_event_ids(script_events: list[Event], report_rows: list[Commentary]) -> list[str]:
    """账本该记哪些事件：以「真的播报过」为准，而不是「日报点评过」。

    日报只写前 report_top_n(=8) 条，播客覆盖 script_material_n(0=整份 shortlist=15)。
    若只拿日报行去记账，第 9~15 名既不在账本里、次日也不会被跨日去重挡住，
    会重新来抢名额（2026-11-27 实际发生：账本只记 7 条）。

    ``--skip-script`` 时没有文稿，退回日报行。
    """
    if script_events:
        return [str(event.event_id) for event in script_events]
    return [str(row.event_id) for row in report_rows]


def _append_coverage(
    *,
    ledger_path: Path,
    date_str: str,
    shortlist: list[ShortlistEntry],
    events: list[Event],
    ocean_dir: Path,
    event_ids: list[str] | None = None,
) -> None:
    """把本次选中的事件写入跨日覆盖账本（幂等）。"""
    from ai_news_podcast.business.coverage.ledger import (
        CoverageEntry,
        append_entry,
        load_ledger,
        save_ledger,
    )

    by_id = {str(event.event_id): event for event in events}
    links_by_event: dict[str, list[str]] = {}
    items_path = Path(ocean_dir) / "items.json"
    if items_path.exists():
        link_by_item: dict[str, str] = {}
        for row in _read_json(items_path):
            if isinstance(row, dict) and row.get("item_id"):
                link_by_item[str(row["item_id"])] = str(row.get("link") or "")
        for event_id, event in by_id.items():
            links_by_event[event_id] = [
                link_by_item[item_id] for item_id in event.item_ids if link_by_item.get(item_id)
            ]

    ledger = load_ledger(ledger_path)
    allowed = {str(x) for x in event_ids} if event_ids is not None else None
    for entry in shortlist:
        if allowed is not None and str(entry.event_id) not in allowed:
            continue
        event = by_id.get(str(entry.event_id))
        if event is None:
            continue
        append_entry(
            ledger,
            CoverageEntry(
                event_id=str(event.event_id),
                title=event.representative_title,
                links=links_by_event.get(str(event.event_id), []),
                subjects=[str(s.get("name") or "") for s in event.labels.subjects if s.get("name")],
                keywords=event.labels.topics,
                first_covered=date_str,
                last_covered=date_str,
                sequence=event.sequence,
                continuity_id=event.continuity_id,
            ),
        )
    save_ledger(ledger_path, ledger)


def load_ocean_items(ocean_dir: Path) -> list[dict[str, Any]]:
    """读取 Stage 2 的 items.json（item_id -> 完整条目，含正文）。"""
    path = Path(ocean_dir) / "items.json"
    if not path.exists():
        return []
    rows = _read_json(path)
    return [row for row in rows if isinstance(row, dict)]


@dataclass
class _EditorialOutputs:
    """S4–S7 的产物与中间结果。"""

    report_rows: list[Commentary]
    report_json_path: Path
    report_review: Any
    report_path: Path
    report_review_path: Path
    script_path: Path | None
    podcast_review: Any | None
    podcast_review_path: Path | None
    # 文稿实际用到的事件（供覆盖账本记录「播报过」）；skip_script 时为空
    script_events: list[Event] = dataclasses.field(default_factory=list)


def _load_pipeline_settings(config_root: Path) -> dict[str, Any]:
    """读取 pipeline_v3.yaml 的 ``pipeline`` 节（路径类配置）。"""
    path = config_root / "pipeline_v3.yaml"
    if not path.is_file():
        return {}
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except (OSError, yaml.YAMLError):
        return {}
    section = data.get("pipeline") if isinstance(data, dict) else {}
    return section if isinstance(section, dict) else {}


def _resolve_data_path(data_root: Path, configured: Any, default_rel: str) -> Path:
    """把配置里的路径解析成绝对路径。

    配置写 ``data/...`` 这类相对路径时，按仓库根（``data_root.parent``）解析，
    避免在任意 cwd 下跑出不同的目录。未配置则用 ``data_root/<default_rel>``。
    """
    text = str(configured or "").strip()
    if not text:
        return data_root / default_rel
    path = Path(text)
    return path if path.is_absolute() else data_root.parent / path


def _resolve_paths(data_root: Path, settings: dict[str, Any]) -> tuple[Path, Path]:
    """解析 (selection_root, ledger_path)。

    此前 ``pipeline.selection_dir`` / ``pipeline.coverage_ledger`` 写在 yaml 里却没人读，
    实际用的是硬编码路径。现在读配置，未配置时退回原默认值（行为不变）。
    """
    selection_root = _resolve_data_path(data_root, settings.get("selection_dir"), "selection")
    ledger_path = _resolve_data_path(
        data_root, settings.get("coverage_ledger"), "coverage/ledger.json"
    )
    return selection_root, ledger_path


def _load_stage1_settings(config_root: Path) -> dict[str, Any]:
    path = config_root / "pipeline_v3.yaml"
    if not path.is_file():
        return {}
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except (OSError, yaml.YAMLError):
        return {}
    stage1 = data.get("stage1") if isinstance(data, dict) else {}
    return stage1 if isinstance(stage1, dict) else {}


def _stage1_int(settings: dict[str, Any], key: str, fallback: int) -> int:
    value = settings.get(key)
    if value is None:
        return fallback
    try:
        return int(value)
    except (TypeError, ValueError):
        logger.warning("stage1.%s 不是整数，使用默认值 %s", key, fallback)
        return fallback


def _stage1_options(
    settings: dict[str, Any],
    *,
    window_hours: int | None = None,
    fetch_fulltext: bool | None = None,
    max_workers: int | None = None,
) -> dict[str, Any]:
    """把 ``pipeline_v3.yaml`` 的 ``stage1`` 节转成采集参数；显式传参优先。

    写死默认值是这里最容易被破坏的地方：配置改了不生效、也没有任何报错。
    """
    if fetch_fulltext is None:
        fetch_fulltext = bool(settings.get("fetch_fulltext", True))
    return {
        "window_hours": window_hours
        if window_hours is not None
        else _stage1_int(settings, "window_hours", 72),
        "max_workers": max_workers
        if max_workers is not None
        else _stage1_int(settings, "max_workers", 8),
        "fetch_fulltext": fetch_fulltext,
        "request_interval": float(settings.get("request_interval", 1.0)),
        "retries": _stage1_int(settings, "retries", 2),
        "timeout": float(settings.get("http_timeout", 20.0)),
        "rsshub_workers": _stage1_int(settings, "rsshub_workers", 4),
        "rsshub_timeout": float(settings.get("rsshub_timeout", 45.0)),
    }


def _load_gh_radar_settings(config_root: Path) -> dict[str, Any]:
    path = config_root / "config.yaml"
    if not path.is_file():
        return {}
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except (OSError, yaml.YAMLError):
        return {}
    radar = data.get("gh_radar") if isinstance(data, dict) else {}
    return radar if isinstance(radar, dict) else {}


def _run_radar_stage(
    *,
    events: list[Event],
    data_dir: Path,
    config_root: Path,
    date_str: str,
    enabled: bool | None,
) -> dict[str, Any] | None:
    """构建项目雷达（独立项目轨，可失败不致命）。

    失败只记 warning，返回 None；正片照常。``enabled=None`` 时读
    ``config/config.yaml`` 的 ``gh_radar.enabled``。
    """
    settings = _load_gh_radar_settings(config_root)
    if enabled is None:
        enabled = bool(settings.get("enabled", False))
    if not enabled:
        logger.info("项目雷达：配置关闭，跳过")
        return None

    from ai_news_podcast.business.pipeline.gh_radar_service import build_radar

    news_titles = [event.representative_title for event in events if event.representative_title]
    try:
        radar = asyncio.run(build_radar(settings, date_str, data_dir, news_titles))
    except Exception:
        logger.warning("项目雷达失败，本期不含雷达栏目", exc_info=True)
        return None
    if not radar.get("projects"):
        logger.info("项目雷达：无候选项目，本期不含雷达栏目")
        return None
    logger.info("项目雷达完成：%s 个项目", len(radar.get("projects") or []))
    return radar


def _load_kg_settings(config_root: Path) -> dict[str, Any]:
    path = config_root / "pipeline_v3.yaml"
    if not path.is_file():
        return {}
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except (OSError, yaml.YAMLError):
        return {}
    stage = data.get("stage2_5") if isinstance(data, dict) else {}
    return stage if isinstance(stage, dict) else {}


def _run_kg_stage(
    *,
    events: list[Event],
    items: list[dict[str, Any]],
    data_root: Path,
    date_str: str,
    config_root: Path,
) -> dict[str, Any]:
    """跑 Stage 2.5 事实层；任何异常都只告警，不阻断主链。"""
    settings = _load_kg_settings(config_root)
    if not settings.get("enabled", True):
        logger.info("Stage 2.5 事实层：配置关闭，跳过")
        return {"enabled": False}
    try:
        from ai_news_podcast.business.pipeline.kg_stage_service import run_facts_stage

        stats = run_facts_stage(
            items=items,
            events=events,
            date_str=date_str,
            config_root=config_root,
            data_root=data_root,
        )
    except Exception:
        logger.warning("Stage 2.5 事实层失败，跳过（不影响主链）", exc_info=True)
        return {"enabled": True, "ok": False, "error": "facts_failed"}
    else:
        logger.info(
            "Stage 2.5 事实层：%s 个事件，%s 条 A / %s 条 B",
            stats.get("events", 0),
            stats.get("cards_a", 0),
            stats.get("cards_b", 0),
        )
        return stats


def _run_frames_stage(
    *,
    events: list[Event],
    ocean_dir: Path,
    shortlist: list[Any],
    data_root: Path,
    date_str: str,
    config_root: Path,
    llm_for: Any,
) -> dict[str, Any]:
    """Stage 2.6：只对 shortlist 事件跑 LLM 框架抽取；失败只告警。"""
    settings = _load_kg_settings(config_root).get("llm_frames") or {}
    if not isinstance(settings, dict) or not settings.get("enabled", False):
        logger.info("Stage 2.6 框架层：配置关闭，跳过")
        return {"enabled": False}
    try:
        from ai_news_podcast.business.kg.frame_stage import run_frames_stage

        items = json.loads((ocean_dir / "items.json").read_text(encoding="utf-8"))
        stats = run_frames_stage(
            events=events,
            items=items,
            event_ids=[str(entry.event_id) for entry in shortlist],
            generate=llm_for("stage2"),
            date_str=date_str,
            data_root=data_root,
            limit=int(settings.get("limit", 15)),
            samples=int(settings.get("samples", 2)),
            workers=int(settings.get("workers", 4)),
        )
    except Exception:
        logger.warning("Stage 2.6 框架层失败，跳过（不影响主链）", exc_info=True)
        return {"enabled": True, "ok": False}
    return stats


def _load_pricing(config_root: Path) -> dict[str, Any]:
    path = config_root / "pipeline_v3.yaml"
    if not path.is_file():
        return {}
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except (OSError, yaml.YAMLError):
        return {}
    llm = data.get("llm") if isinstance(data, dict) else {}
    return (llm or {}).get("pricing") or {}


def _write_llm_usage(*, config_root: Path, editorial_root: Path, date_str: str) -> None:
    """把本次运行的 LLM token 用量与费用估算写入 editorial 目录（进 artifact）。"""
    from ai_news_podcast.business.pipeline.llm_usage_service import estimate_cost, snapshot

    usage = snapshot()
    if not usage:
        return
    payload = {
        "usage": usage,
        "estimate": estimate_cost(usage, _load_pricing(config_root)),
    }
    _write_json(editorial_root / date_str / "llm_usage.json", payload)
    logger.info("LLM 用量：%s", payload["estimate"])


def _load_verified_facts(data_root: Path, date_str: str, config_root: Path) -> dict[str, list[str]]:
    """读取 Stage 2.5 的 A 档事实。开关关闭 / 文件缺失时返回空 dict。"""
    from ai_news_podcast.business.editorial.config import load_config
    from ai_news_podcast.business.editorial.verified_facts import (
        facts_by_item,
        load_a_cards,
    )

    editorial_cfg = load_config(config_root / "editorial_v3.yaml")
    if not editorial_cfg.inject_verified_facts:
        return {}
    try:
        cards = load_a_cards(data_root / "facts", date_str, grades=editorial_cfg.fact_grades)
    except OSError:
        logger.warning("读取 Stage 2.5 事实失败，跳过已核验事实注入", exc_info=True)
        return {}
    if not cards:
        return {}
    logger.info("Stage 2.5 已核验事实：%s 条 A 档", len(cards))
    return facts_by_item(cards)


def _run_editorial_stages(
    *,
    shortlist: list[ShortlistEntry],
    events: list[Event],
    item_evidence: dict[str, str],
    item_sources: dict[str, dict[str, str]],
    editorial_root: Path,
    date_str: str,
    config_root: Path,
    llm_for: Callable[[str], LLMCall],
    skip_script: bool,
    verified_by_item: dict[str, list[str]] | None = None,
    radar_text: str = "",
) -> _EditorialOutputs:
    """S4 日报生成 → S5 日报点评 → S6 文稿生成 → S7 播客点评。"""
    from ai_news_podcast.business.editorial.commentary import build_commentaries
    from ai_news_podcast.business.editorial.config import load_config as load_editorial_config
    from ai_news_podcast.business.editorial.prompts import select_script_material
    from ai_news_podcast.business.editorial.report import render_daily_report
    from ai_news_podcast.business.editorial.review import (
        build_podcast_review,
        build_report_review,
    )
    from ai_news_podcast.business.editorial.script import build_script, script_evidence_text

    editorial_dir = editorial_root / date_str
    editorial_cfg = config_root / "editorial_v3.yaml"

    # S4：日报正文（事实底稿来自 Stage 2 全文证据）
    report_rows: list[Commentary] = build_commentaries(
        shortlist,
        events,
        llm_for("stage4"),
        item_evidence=item_evidence,
        item_sources=item_sources,
        config_path=editorial_cfg,
        verified_by_item=verified_by_item,
    )
    report_json_path = _write_json(
        editorial_dir / "report.json", [row.to_dict() for row in report_rows]
    )
    report_path = editorial_dir / f"daily_report_{date_str}.md"
    report_path.write_text(render_daily_report(report_rows, date_str=date_str), encoding="utf-8")
    logger.info("S4 完成：日报 %s 条，%s", len(report_rows), report_path)

    # S5：对已生成的日报做点评
    report_review = build_report_review(
        report_rows,
        events,
        llm_for("stage5"),
        item_evidence=item_evidence,
        config_path=editorial_cfg,
    )
    report_review_path = _write_json(editorial_dir / "report_review.json", report_review.to_dict())
    logger.info("S5 完成：日报点评 %s 条", len(report_review.items))

    # S6：用事实底稿生成播客文稿（不消费点评）
    script_path: Path | None = None
    podcast_review_path: Path | None = None
    podcast_review: Any | None = None
    script_events: list[Event] = []
    if not skip_script:
        script_text = build_script(
            shortlist,
            events,
            item_evidence,
            llm_for("stage6"),
            config_path=editorial_cfg,
            radar_text=radar_text,
        )
        script_path = Path("site") / "episodes" / f"{date_str}.txt"
        script_path.parent.mkdir(parents=True, exist_ok=True)
        script_path.write_text(script_text + "\n", encoding="utf-8")
        logger.info("S6 完成：%s", script_path)

        # S7：对已生成的文稿做点评 + show notes；
        # fact_check_notes 用与 S6 同源的底稿做确定性核对
        evidence_for_review = script_evidence_text(
            shortlist, events, item_evidence, load_editorial_config(editorial_cfg)
        )
        if radar_text.strip():
            evidence_for_review = f"{evidence_for_review}\n{radar_text}"
        podcast_review = build_podcast_review(
            script_text,
            report_rows,
            events,
            llm_for("stage7"),
            config_path=editorial_cfg,
            evidence_text=evidence_for_review,
        )
        podcast_review_path = _write_json(
            editorial_dir / "podcast_review.json", podcast_review.to_dict()
        )
        logger.info("S7 完成：播客点评 %s 章", len(podcast_review.chapters))
        # 与文稿 prompt 同一口径，账本据此记录「这一期到底讲了哪些事件」
        script_events = select_script_material(
            shortlist, events, load_editorial_config(editorial_cfg)
        )

    return _EditorialOutputs(
        report_rows=report_rows,
        report_json_path=report_json_path,
        report_review=report_review,
        report_path=report_path,
        report_review_path=report_review_path,
        script_path=script_path,
        podcast_review=podcast_review,
        podcast_review_path=podcast_review_path,
        script_events=script_events,
    )


def build_brief_compat(
    *,
    date_str: str,
    events: list[Event],
    shortlist: list[ShortlistEntry],
    ocean_dir: Path,
    report_rows: list[Commentary] | None = None,
    report_review: Any | None = None,
    podcast_review: Any | None = None,
    radar: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """把 Stage 2/3/4 产物转成旧 publish 能消费的 brief 结构。

    旧 `podcast-publish` 依赖 `data/briefs/brief_{date}.json` 的 thesis/stories/metadata/radar；
    这里只做兼容转换，不改 publish 逻辑，保证新链可以直接复用 Stage 8/9。
    """
    item_rows = load_ocean_items(ocean_dir)
    items_by_id = {str(row.get("item_id")): row for row in item_rows}
    event_by_id = {str(event.event_id): event for event in events}
    stories: list[dict[str, Any]] = []
    for index, entry in enumerate(shortlist):
        event = event_by_id.get(str(entry.event_id))
        if event is None:
            continue
        member_items: list[dict[str, Any]] = []
        for item_id in event.item_ids:
            row = items_by_id.get(str(item_id))
            if not row:
                continue
            member_items.append(
                {
                    "id": str(item_id),
                    "title": str(row.get("title") or ""),
                    "link": str(row.get("link") or ""),
                    "source_name": str(row.get("source_label") or row.get("source") or ""),
                    "published_at": str(row.get("published_at") or ""),
                    "summary": str(row.get("summary") or ""),
                }
            )
        components = entry.components or {}
        scores = {
            "impact_scope": round(float(components.get("impact", 0.0))),
            "novelty": round(float(components.get("novelty", 0.0))),
            "explainability": round(float(components.get("narratability", 0.0))),
            "listener_relevance": round(float(components.get("audience_fit", 0.0))),
            "source_richness": round(float(components.get("evidence", 0.0))),
        }
        stories.append(
            {
                "cluster_id": index,
                "representative_title": event.representative_title,
                "role": "main" if index == 0 else "support",
                "role_emoji": "🔴" if index == 0 else "⚪",
                "total_score": int(sum(scores.values())),
                "scores": scores,
                "context": {
                    "factual_summary": [event.summary or event.representative_title],
                    "historical_background": "",
                    "sources_ranked": [
                        {"name": item["source_name"], "link": item["link"]}
                        for item in member_items[:5]
                    ],
                },
                "items": member_items,
            }
        )
    # total_raw 必须是**真实采集条目数**（items.json 的行数），不是「事件来源数之和」。
    # 2026-11-29 修之前用 sum(event.source_count)：11-28 报 525，而真实 items 是 598，
    # 于是「去重率」算出来 2%，真实是 16.2%——差 8 倍，任何按这两个字段
    # 评估去重效果的人都会被误导。
    # 用**原始行数**而不是 items_by_id 的长度：后者按 item_id 去重过，
    # 会把「采集到的总条数」报小（11-28 实测 598 行 / 571 个唯一 id）。
    raw_count = len(item_rows) if item_rows else sum(max(1, event.source_count) for event in events)
    return {
        "thesis": stories[0]["representative_title"] if stories else "",
        "stories": stories,
        "metadata": {
            "generated_at": utc_now_iso(),
            "total_raw": raw_count,
            # 语义与旧链（processor_service）对齐：
            #   total_raw      = 采集条目总数（items.json 行数）
            #   total_deduped  = 去重后进入事件的条目数（被跨日覆盖/标题近似/语义重复的已剔除）
            #   total_clusters = 事件（簇）数
            # 之前 total_deduped 直接填 len(events)，与 total_clusters 完全相同，
            # 让人误以为去重和聚类是同一件事、看不出中间环节丢了多少。
            "total_deduped": sum(len(event.item_ids) for event in events) or len(events),
            "total_clusters": len(events),
            "pipeline": "v3",
            "shortlist": len(shortlist),
        },
        "radar": radar or {"date": date_str, "projects": []},
        "report_rows": [row.to_dict() for row in (report_rows or [])],
        "report_review": report_review.to_dict() if report_review else {},
        "podcast_review": podcast_review.to_dict() if podcast_review else {},
    }


def _build_semantic_labeler(
    config_root: Path,
    llm_cfg: Any | None,
    llm_call_factory: LLMCallFactory | None,
    stage_options: dict[str, dict[str, Any]] | None,
) -> Any | None:
    """按配置构造 Stage 2 语义标注器；默认关闭，失败不影响主链。"""
    ocean_config_path = config_root / "ocean_v3.yaml"
    if not ocean_config_path.is_file():
        return None
    ocean_cfg = yaml.safe_load(ocean_config_path.read_text(encoding="utf-8")) or {}
    semantic_cfg = dict((ocean_cfg.get("labels") or {}).get("semantic") or {})
    if not semantic_cfg.get("enabled") or (llm_cfg is None and llm_call_factory is None):
        return None
    from ai_news_podcast.business.ocean.semantic import SemanticLabeler
    from ai_news_podcast.business.ocean.taxonomy import default_taxonomy

    stage2_call = (
        llm_call_factory("stage2")
        if llm_call_factory is not None
        else make_llm_call(llm_cfg, "stage2", (stage_options or {}).get("stage2"))
    )
    return SemanticLabeler(
        stage2_call,
        default_taxonomy(),
        min_confidence=float(semantic_cfg.get("min_confidence", 0.6)),
        batch_size=int(semantic_cfg.get("batch_size", 20)),
    )


def _load_ai_keywords(config_root: Path) -> list[str]:
    """从 recommend_v3.yaml 读 AI 关键词，保证两条推荐路的 AI 门槛同一口径。"""
    try:
        from ai_news_podcast.business.recommend.config import RecommendConfig

        cfg = RecommendConfig.load(config_root / "recommend_v3.yaml")
        return list(cfg.recall.ai_text_keywords)
    except Exception:
        logger.warning("读取 AI 关键词失败，图谱推荐将不做 AI 门槛", exc_info=True)
        return []


def _run_stage3(
    *,
    events: list[Event],
    date_str: str,
    data_root: Path,
    config_root: Path,
    ocean_dir: Path,
    pipeline_settings: dict[str, Any],
    recommend_mode: str,
    llm_judge: Any,
) -> list[Any]:
    """Stage 3 分发：``pipeline``（A 方案，默认）或 ``graph``（B 方案）。

    时效基准固定为「该日北京时间 12:00」，与评测脚本同一口径；
    不能交给 recommend() 内部的 datetime.now()（凌晨跑会把时效算成 0 小时）。
    """
    if recommend_mode == "graph":
        return _recommend_with_graph_mode(
            events=events,
            date_str=date_str,
            data_root=data_root,
            config_root=config_root,
            ocean_dir=ocean_dir,
            pipeline_settings=pipeline_settings,
        )
    from ai_news_podcast.business.recommend.base import reference_time_for_day
    from ai_news_podcast.business.recommend.service import recommend

    return recommend(
        events,
        config_path=config_root / "recommend_v3.yaml",
        reference_time=reference_time_for_day(date_str),
        llm_judge=llm_judge,
    )


def _recommend_with_graph_mode(
    *,
    events: list[Event],
    date_str: str,
    data_root: Path,
    config_root: Path,
    ocean_dir: Path,
    pipeline_settings: dict[str, Any],
) -> list[Any]:
    """方案 B：抽取关系 → 增量合并当天图 → 图谱打分推荐。

    独立成函数有两个原因：``run_v3_pipeline`` 已经太长（超 mccabe/语句数上限）；
    并且图谱这条路**失败时应该退回 A 方案**，包在这一层里更好处理。
    """
    from ai_news_podcast.business.kg.entity_relations import (
        extract_relations,
        load_company_parser,
    )
    from ai_news_podcast.business.kg.knowledge_graph import (
        build_day_graph,
        load_graph,
        merge_day_graph,
    )
    from ai_news_podcast.business.kg.lexicon import KGlexicon
    from ai_news_podcast.business.pipeline.recommend_graph_service import (
        recommend_with_graph,
    )
    from ai_news_podcast.business.recommend.base import reference_time_for_day

    lex = KGlexicon.load(config_root / "nlp")
    parser = load_company_parser(lex)
    items = json.loads((ocean_dir / "items.json").read_text(encoding="utf-8"))
    items = [row for row in items if not str(row.get("dup_of") or "")]
    relations = extract_relations(items, lexicon=lex, parser=parser) if parser else None
    day_graph = build_day_graph(
        [event.to_dict() for event in events],
        relations=[row.to_dict() for row in relations.relations] if relations else [],
        day=date_str,
    )
    merge_day_graph(
        data_root,
        day_graph,
        keep_days=int(pipeline_settings.get("graph_retention_days", 90) or 90),
        today=date_str,
    )
    result = recommend_with_graph(
        events,
        load_graph(data_root),
        ai_text_keywords=tuple(_load_ai_keywords(config_root)),
        reference_time=reference_time_for_day(date_str),
    )
    logger.info("Stage 3（图谱模式）完成：shortlist=%s", len(result.shortlist))
    return result.shortlist


def run_v3_pipeline(
    date_str: str,
    *,
    data_dir: str | Path = DEFAULT_DATA_DIR,
    config_dir: str | Path = DEFAULT_CONFIG_DIR,
    rsshub_base: str | None = None,
    window_hours: int | None = None,
    fetch_fulltext: bool | None = None,
    max_workers: int | None = None,
    llm_cfg: Any | None = None,
    llm_call_factory: LLMCallFactory | None = None,
    stage_options: dict[str, dict[str, Any]] | None = None,
    llm_judge: LLMJudge | None = None,
    skip_script: bool = False,
    update_ledger: bool = True,
    radar_enabled: bool | None = None,
    cluster_mode: str = "components",
    recommend_mode: str = "pipeline",
) -> V3RunResult:
    """串联 Stage 1→7（S1–S7），返回产物路径。

    Stage 1 的采集参数（``window_hours`` / ``fetch_fulltext`` / ``max_workers``）
    传 ``None`` 时读 ``config/pipeline_v3.yaml`` 的 ``stage1`` 节，显式传参才覆盖。
    不要再在签名里写死默认值——那会让配置文件形同虚设。
    """
    from ai_news_podcast.business.pipeline.llm_usage_service import reset as _reset_usage

    _reset_usage()
    data_root = Path(data_dir)
    config_root = Path(config_dir)
    raw_dir = data_root / "raw"
    ocean_root = data_root / "ocean"
    pipeline_settings = _load_pipeline_settings(config_root)
    selection_root, ledger_path = _resolve_paths(data_root, pipeline_settings)
    editorial_root = data_root / "editorial"

    ocean_dir = ocean_root / date_str

    # ---- Stage 1 采集入海 ----
    from ai_news_podcast.business.collect.runner import collect_and_write
    from ai_news_podcast.business.recommend.base import reference_time_for_day

    raw_path = collect_and_write(
        config_root / "sources_v3.yaml",
        date_str,
        raw_dir / f"raw-{date_str}.json.gz",
        rsshub_base=rsshub_base,
        **_stage1_options(
            _load_stage1_settings(config_root),
            window_hours=window_hours,
            fetch_fulltext=fetch_fulltext,
            max_workers=max_workers,
        ),
        # 采集窗口的「现在」必须锚定到**指定日期**，不能用 datetime.now()。
        # 2026-12-02 踩过：补跑历史日期时 collect_all 默认 now=datetime.now()，
        # 于是「2026-11-27」那一份 events.json 里 574 个事件有 456 个是
        # 11-29~12-02 的新闻——按日期补跑根本没有回溯效果，A/B 对比全部作废。
        now=reference_time_for_day(date_str),
    )
    logger.info("Stage 1 完成：%s", raw_path)

    # ---- Stage 2 新闻潮汐 ----
    from ai_news_podcast.business.ocean.build import build_ocean

    semantic_labeler = _build_semantic_labeler(
        config_root, llm_cfg, llm_call_factory, stage_options
    )

    ocean_kwargs = {
        "date_str": date_str,
        "history_dir": ocean_root,
        "ledger_path": ledger_path,
        "config_path": config_root / "ocean_v3.yaml",
        # A/B 对比开关：components（A 方案）/ triples（B 方案）；下游产出结构一致
        "mode": cluster_mode,
    }
    if semantic_labeler is not None:
        ocean_kwargs["semantic_labeler"] = semantic_labeler
    snapshot = build_ocean(raw_path, **ocean_kwargs)
    events: list[Event] = list(snapshot.events)
    events_path = ocean_dir / "events.json"
    logger.info("Stage 2 完成（cluster_mode=%s）：%s 个事件", cluster_mode, len(events))

    # ---- Stage 2b 项目雷达（独立项目轨，可失败不阻断主链） ----
    radar = _run_radar_stage(
        events=events,
        data_dir=data_root,
        config_root=config_root,
        date_str=date_str,
        enabled=radar_enabled,
    )
    radar_text = ""
    if radar:
        from ai_news_podcast.business.pipeline.material_service import build_radar_text

        radar_text = build_radar_text(radar)

    # ---- Stage 2.5 知识图谱（可失败，不阻断 Stage 3） ----
    _run_kg_stage(
        events=events,
        items=snapshot.items,
        data_root=data_root,
        date_str=date_str,
        config_root=config_root,
    )

    def _llm_for_factory(stage: str) -> LLMCall:
        if llm_call_factory is not None:
            return llm_call_factory(stage)
        if llm_cfg is None:
            raise ValueError("需要提供 llm_cfg 或 llm_call_factory 才能调用 LLM")
        return make_llm_call(llm_cfg, stage, (stage_options or {}).get(stage))

    _llm_for = _llm_for_factory

    # ---- Stage 3 选题推荐 ----
    if llm_judge is None and (llm_cfg is not None or llm_call_factory is not None):
        llm_judge = make_llm_judge(_llm_for_factory("stage3"))
    shortlist = _run_stage3(
        events=events,
        date_str=date_str,
        data_root=data_root,
        config_root=config_root,
        ocean_dir=ocean_dir,
        pipeline_settings=pipeline_settings,
        recommend_mode=recommend_mode,
        llm_judge=llm_judge,
    )
    shortlist_path = _write_json(
        selection_root / date_str / "shortlist.json",
        [entry.to_dict() for entry in shortlist],
    )
    logger.info("Stage 3 完成：shortlist=%s", len(shortlist))

    _run_frames_stage(
        events=events,
        ocean_dir=ocean_dir,
        shortlist=shortlist,
        data_root=data_root,
        date_str=date_str,
        config_root=config_root,
        llm_for=_llm_for,
    )

    editorial = _run_editorial_stages(
        shortlist=shortlist,
        events=events,
        item_evidence=load_item_evidence(ocean_dir),
        item_sources=load_item_sources(ocean_dir),
        editorial_root=editorial_root,
        date_str=date_str,
        config_root=config_root,
        llm_for=_llm_for,
        skip_script=skip_script,
        verified_by_item=_load_verified_facts(data_root, date_str, config_root),
        radar_text=radar_text,
    )
    report_rows = editorial.report_rows

    _write_llm_usage(config_root=config_root, editorial_root=editorial_root, date_str=date_str)

    brief = build_brief_compat(
        date_str=date_str,
        events=events,
        shortlist=shortlist,
        ocean_dir=ocean_dir,
        report_rows=report_rows,
        report_review=editorial.report_review,
        podcast_review=editorial.podcast_review,
        radar=radar,
    )
    brief_path = _write_json(data_root / "briefs" / f"brief_{date_str}.json", brief)
    logger.info("S4–S7 兼容 brief：%s", brief_path)

    if update_ledger:
        broadcast_ids = _broadcast_event_ids(editorial.script_events, report_rows)
        _append_coverage(
            ledger_path=ledger_path,
            date_str=date_str,
            shortlist=shortlist,
            events=events,
            ocean_dir=ocean_dir,
            event_ids=broadcast_ids,
        )

    return V3RunResult(
        date=date_str,
        raw_path=Path(raw_path),
        ocean_dir=ocean_dir,
        events_path=events_path,
        shortlist_path=shortlist_path,
        commentary_path=editorial.report_json_path,
        report_path=editorial.report_path,
        report_review_path=editorial.report_review_path,
        podcast_review_path=editorial.podcast_review_path,
        script_path=editorial.script_path,
        brief_path=brief_path,
    )
