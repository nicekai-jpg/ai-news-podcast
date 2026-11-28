"""Pipeline runner — 数据基础层。

职责：抓取 → 三层去重 → DBSCAN 聚类 → 五维打分 → 保存 brief JSON。

上层业务（播客、科技日报等）均通过 run_pipeline() 获取当日的 episode_brief，
不允许直接调用 fetch_all() 或 process()。

使用示例::

    brief = await run_pipeline(cfg, sources, date_str="2026-06-02", data_dir=Path("data"))
"""

from __future__ import annotations

import logging
import re
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from ai_news_podcast.business.events import StageCompleted, StageFailed, StageStarted, event_bus
from ai_news_podcast.business.pipeline.dedup_service import (
    get_recent_broadcasted_texts,
    get_recent_broadcasted_urls,
    semantic_dedup,
)
from ai_news_podcast.business.pipeline.fetcher_service import fetch_all
from ai_news_podcast.business.pipeline.gh_radar_service import build_radar
from ai_news_podcast.business.pipeline.ingest_filter_service import filter_ingested_items
from ai_news_podcast.business.pipeline.processor_service import process, save_brief
from ai_news_podcast.data.config.models_dao import AppConfig
from ai_news_podcast.data.utils_dao import read_json

log = logging.getLogger(__name__)

_REPO_SLUG_RE = re.compile(r"github\.com/([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+)")
_NON_REPO_SUFFIXES = (
    ".git",
    ".md",
    ".json",
    ".yml",
    ".yaml",
    ".xml",
    ".png",
    ".svg",
    ".jpg",
    ".txt",
)


def _collect_news_repo_slugs(raw_items: list[Any]) -> list[str]:
    """从当日新闻流抽取 owner/repo 形态的 GitHub 仓库链接(雷达 D4 源)。

    GitHub 抓取器源(source_name 含 "github")优先排序;同一仓库去重。
    """
    seen: set[str] = set()
    primary: list[str] = []
    secondary: list[str] = []
    for item in raw_items:
        src_name = str(getattr(item, "source_name", "")).lower()
        text = " ".join(
            str(getattr(item, attr, ""))
            for attr in ("link", "normalized_link", "title", "full_text_snippet")
        )
        for m in _REPO_SLUG_RE.finditer(text):
            slug = m.group(1).rstrip("/")
            if slug in seen or slug.endswith(_NON_REPO_SUFFIXES):
                continue
            seen.add(slug)
            (primary if "github" in src_name else secondary).append(slug)
    return primary + secondary


def _make_radar_intro_fallback(llm_cfg: dict[str, Any]) -> Callable[[str, str, str], str | None]:
    """雷达「项目简介」的 LLM 兜底:README 抽取不到时,让 LLM 依据原文写一两句。"""

    def _fallback(repo: str, description: str, readme: str) -> str | None:
        from ai_news_podcast.business.pipeline.llm_client_service import call_llm

        prompt = (
            f"下面是某开源项目的信息:\n仓库:{repo}\nGitHub 描述:{description}\n"
            f"README 节选:\n{readme[:4000]}\n\n"
            "你是资深科技媒体编辑。请只依据上面信息,用简体中文按下面的固定模板介绍这个开源项目,"
            "内容要充实、具体,但不要编造功能或数字。严格只输出模板内容"
            "(不要重复输入信息,不要多余文字,不要 markdown 加粗):\n"
            "这是什么：<2-3 句,说明它做什么、解决什么问题>\n"
            "核心特性：\n- <特性一>：<一句话说明>\n- <特性二>：<一句话说明>\n- <特性三>：<一句话说明>\n"
            "适合谁：<一句话,哪类人或场景适合用>\n"
            "为什么值得关注：<一句话,亮点或趋势(不要编造具体数字)>"
        )
        return call_llm(prompt, llm_cfg)

    return _fallback


def _to_dict(cfg: AppConfig | dict[str, Any]) -> dict[str, Any]:
    """Convert AppConfig back to dict for backward compatibility."""
    if isinstance(cfg, dict):
        return cfg
    # AppConfig is a dataclass — convert to dict recursively
    import dataclasses
    import json

    return json.loads(json.dumps(dataclasses.asdict(cfg), default=str))


def _align_dedup_window(
    processing_cfg: dict[str, Any], ingest_stats: dict[str, Any]
) -> dict[str, Any]:
    """让三层去重的比较窗口至少覆盖 ingest 实际放行的跨度。

    ingest 在 36h 内条目不足 20 条时会回退到 96h；若去重仍用 48h，
    36~96h 的旧条目两两比对全部超出窗口，等于永远不参与去重。
    """
    dedup_window = int(processing_cfg.get("dedup", {}).get("dedup_window_hours", 48))
    effective = max(dedup_window, int(ingest_stats.get("window_hours") or 0))
    if effective == dedup_window:
        return processing_cfg
    log.info(
        "Dedup window widened to %sh to cover ingest window (config was %sh)",
        effective,
        dedup_window,
    )
    return {
        **processing_cfg,
        "dedup": {**processing_cfg.get("dedup", {}), "dedup_window_hours": effective},
    }


async def run_pipeline(  # noqa: PLR0915
    cfg: AppConfig | dict[str, Any],
    sources: list[Any],
    date_str: str,
    data_dir: Path,
    *,
    force_refresh: bool = False,
) -> dict[str, Any]:
    """执行数据基础管线，返回当日 episode_brief。

    Parameters
    ----------
    cfg:
        AppConfig 实例或兼容的 dict。
    sources:
        由 load_sources() 读取的信源列表。
    date_str:
        日期字符串，格式 ``YYYY-MM-DD``，用于命名 brief 文件。
    data_dir:
        数据目录（例如 ``<root>/data``），brief JSON 保存于此。
    force_refresh:
        若为 True，则忽略已有 brief 文件，强制重新抓取并处理。

    Returns
    -------
    dict
        episode_brief 字典，包含 ``thesis``、``stories``、``metadata`` 等字段。
    """
    cfg_dict = _to_dict(cfg)
    brief_path = data_dir / "briefs" / f"brief_{date_str}.json"

    # ── 复用已有 brief ──────────────────────────────────────────────────────
    if brief_path.exists() and not force_refresh:
        log.info("Found existing brief at %s — skipping fetch and process", brief_path)
        brief = read_json(brief_path)
        if brief and isinstance(brief, dict) and brief.get("stories") is not None:
            log.info(
                "Loaded brief: %d stories (main=%d, supporting=%d, quick=%d)",
                len(brief.get("stories", [])),
                sum(1 for s in brief.get("stories", []) if s.get("role") == "main"),
                sum(1 for s in brief.get("stories", []) if s.get("role") == "supporting"),
                sum(1 for s in brief.get("stories", []) if s.get("role") == "quick"),
            )
            return brief
        log.warning("Existing brief at %s appears invalid, re-running pipeline", brief_path)

    # ── Stage 1: 抓取 ───────────────────────────────────────────────────────
    fetch_cfg = cfg_dict.get("fetch", {})
    processing_cfg = cfg_dict.get("processing", {})

    timeout_seconds = int(fetch_cfg.get("timeout_seconds", 20))
    connect_timeout = int(fetch_cfg.get("connect_timeout", 5))
    user_agent = str(fetch_cfg.get("user_agent") or "ai-news-podcast/0.1")
    max_items_per_feed = int(fetch_cfg.get("max_items_per_feed", 30))
    max_pages = int(processing_cfg.get("max_pages", 80))

    log.info("Stage 1 [pipeline]: fetching RSS feeds …")
    event_bus.emit(StageStarted(stage="fetch", episode_id=date_str, timestamp=datetime.now(tz=UTC)))
    raw_items = await fetch_all(
        sources,
        timeout_seconds=timeout_seconds,
        connect_timeout=connect_timeout,
        user_agent=user_agent,
        max_items_per_feed=max_items_per_feed,
        max_pages=max_pages,
    )

    if not raw_items:
        log.warning("No items fetched — pipeline aborted")
        event_bus.emit(
            StageFailed(
                stage="fetch",
                episode_id=date_str,
                error="No items fetched",
                timestamp=datetime.now(tz=UTC),
            )
        )
        return {"stories": [], "thesis": "", "metadata": {"total_raw": 0, "error": "no_items"}}

    log.info("Stage 1 [pipeline]: fetched %d raw items", len(raw_items))
    event_bus.emit(
        StageCompleted(
            stage="fetch", episode_id=date_str, duration_ms=0, result={"count": len(raw_items)}
        )
    )

    # ── Stage 1.5: 时间窗 / 话题关键词 / 单源配额 ──────────────────────────
    # 这些配置此前只写在 config.yaml 里、代码从未读取，导致旧闻/单源霸榜/非 AI 内容进入素材池。
    raw_items, ingest_stats = filter_ingested_items(
        raw_items, selection_cfg=cfg_dict.get("selection") or {}
    )
    if not raw_items:
        log.warning("No items left after ingest filter — pipeline aborted")
        return {
            "stories": [],
            "thesis": "",
            "metadata": {
                "total_raw": 0,
                "error": "no_items_after_filter",
                "ingest_filter": ingest_stats,
            },
        }

    # ── 跨期历史去重 ──────────────────────────────────────────────────────────
    dedup_details: list[dict[str, Any]] = []
    dedup_cfg = processing_cfg.get("dedup", {})
    recent_episodes_limit = int(dedup_cfg.get("recent_episodes_limit", 14))
    semantic_model = str(dedup_cfg.get("semantic_model", "paraphrase-multilingual-MiniLM-L12-v2"))

    episodes_index = data_dir / "episodes.json"
    recent_urls = get_recent_broadcasted_urls(
        episodes_index, limit=recent_episodes_limit, current_episode_id=date_str
    )
    if recent_urls:
        filtered_items = []
        for item in raw_items:
            if item.normalized_link in recent_urls:
                dedup_details.append(
                    {
                        "title": item.title,
                        "link": item.link,
                        "source": item.source_name,
                        "reason": "cross_episode_url",
                        "detail": "URL matches a recently broadcasted article.",
                    }
                )
            else:
                filtered_items.append(item)

        filtered_count = len(raw_items) - len(filtered_items)
        raw_items = filtered_items
        if filtered_count > 0:
            log.info(
                "Cross-episode dedup: filtered out %d already broadcasted articles, %d items remaining",
                filtered_count,
                len(raw_items),
            )

    # ── 跨期语义相似度去重 ──────────────────────────────────────────────────────
    recent_records = get_recent_broadcasted_texts(
        episodes_index, limit=recent_episodes_limit, current_episode_id=date_str
    )
    if recent_records and raw_items:
        raw_items, semantic_details = semantic_dedup(
            raw_items,
            recent_records,
            dedup_cfg,
            semantic_model=semantic_model,
        )
        dedup_details.extend(semantic_details)

    # ── Stage 2: 处理（三层去重 → DBSCAN 聚类 → 五维打分） ──────────────────
    log.info("Stage 2 [pipeline]: dedup → cluster → score …")
    event_bus.emit(
        StageStarted(stage="process", episode_id=date_str, timestamp=datetime.now(tz=UTC))
    )
    brief = process(raw_items, processing_cfg=_align_dedup_window(processing_cfg, ingest_stats))

    # ── 注入过滤/去重统计 ──────────────────────────────────────────────────────
    brief.setdefault("metadata", {})["dedup_details"] = dedup_details
    brief.setdefault("metadata", {})["ingest_filter"] = ingest_stats

    # ── Stage 2b: 项目雷达(独立项目轨,可失败不致命) ──────────────────────
    gh_radar_cfg = cfg_dict.get("gh_radar", {})
    if gh_radar_cfg.get("enabled", True):
        event_bus.emit(
            StageStarted(stage="gh_radar", episode_id=date_str, timestamp=datetime.now(tz=UTC))
        )
        try:
            news_titles = [item.title for item in raw_items]
            news_repos = _collect_news_repo_slugs(raw_items)
            brief["radar"] = await build_radar(
                gh_radar_cfg,
                date_str,
                data_dir,
                news_titles,
                news_repos=news_repos,
                intro_fallback=_make_radar_intro_fallback(cfg_dict.get("llm", {})),
            )
            event_bus.emit(
                StageCompleted(
                    stage="gh_radar",
                    episode_id=date_str,
                    duration_ms=0,
                    result={"projects": len(brief["radar"].get("projects", []))},
                )
            )
        except Exception as e:  # 雷达必须可失败不致命
            log.warning("项目雷达失败,当期正片不含雷达栏目: %s", e, exc_info=True)
            event_bus.emit(
                StageFailed(
                    stage="gh_radar",
                    episode_id=date_str,
                    error=f"{type(e).__name__}: {e}",
                    timestamp=datetime.now(tz=UTC),
                )
            )

    # ── 持久化 brief ─────────────────────────────────────────────────────────
    data_dir.mkdir(parents=True, exist_ok=True)
    save_brief(brief, brief_path)

    log.info(
        "Pipeline complete: %d stories (main=%d, supporting=%d, quick=%d) → %s",
        len(brief.get("stories", [])),
        sum(1 for s in brief.get("stories", []) if s.get("role") == "main"),
        sum(1 for s in brief.get("stories", []) if s.get("role") == "supporting"),
        sum(1 for s in brief.get("stories", []) if s.get("role") == "quick"),
        brief_path,
    )
    event_bus.emit(
        StageCompleted(
            stage="process",
            episode_id=date_str,
            duration_ms=0,
            result={"stories": len(brief.get("stories", []))},
        )
    )

    return brief
