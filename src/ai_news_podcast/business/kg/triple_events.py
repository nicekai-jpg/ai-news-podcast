"""Stage 2 方案 B：三元组 → 事件（编排层）。

放在 ``business.kg`` 而不是 ``business.ocean``，原因是 import-linter 的分层：
``business.kg`` 在 ``business.ocean`` **之上**，``ocean`` 不能 import ``kg``，
反过来可以。所以「抽三元组 → 聚类 → 组装 Event」整条 B 方案链路归这里，
``ocean.build`` 只负责在 ``mode == "triples"`` 时调一次 ``build_triple_events``，
并把证据分/标签合并这些 ``ocean`` 侧的能力**当函数传进来**（不反向 import）。
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from ai_news_podcast.business.contracts import Event, Item, make_event_id, utc_now_iso
from ai_news_podcast.business.kg.triple_cluster import (
    TripleCluster,
    cluster_by_triples,
)
from ai_news_podcast.business.kg.triple_extract import extract_triples
from ai_news_podcast.business.ocean.former_registry import register_former

log = logging.getLogger(__name__)


@dataclass
class TripleEventResult:
    """方案 B 的产物：事件列表 + 统计（写进 manifest，解释覆盖率）。"""

    events: list[Event] = field(default_factory=list)
    stats: dict[str, Any] = field(default_factory=dict)


def build_triple_events(
    items: list[Item],
    *,
    evidence_fn: Callable[[list[Item]], Any],
    merge_labels_fn: Callable[[list[Item], Any], Any],
    latest_tier_fn: Callable[[list[Item]], int],
    parse_time_fn: Callable[[str], Any],
    clean_text_fn: Callable[[str], str],
    config: dict[str, Any],
) -> TripleEventResult:
    """抽三元组 → 聚成簇 → 组装 Event。

    四个 ``*_fn`` 是 ``ocean`` 侧的实现（证据分、标签合并、来源分级、时间解析、
    文本清洗），由调用方注入，保证 B 方案产出的事件在结构上与 A 方案完全可比。
    """
    if not items:
        return TripleEventResult(stats={"mode": "triples", "clusters": 0})

    extracted = extract_triples([item.to_dict() for item in items], n_process=1)
    outcome = cluster_by_triples(items, extracted.triples, config=config)

    by_id = {item.item_id: item for item in items}
    events: list[Event] = []
    for cluster in outcome.clusters:
        members = [by_id[item_id] for item_id in cluster.item_ids if item_id in by_id]
        if not members:
            continue
        events.append(
            _assemble_event(
                cluster,
                members,
                evidence_fn=evidence_fn,
                merge_labels_fn=merge_labels_fn,
                latest_tier_fn=latest_tier_fn,
                parse_time_fn=parse_time_fn,
                clean_text_fn=clean_text_fn,
                title_subject=extracted.title_subjects.get(cluster.representative_item_id, ""),
            )
        )

    stats = dict(outcome.stats)
    stats["extract"] = extracted.stats.to_dict()
    log.info(
        "方案 B 事件成形：%s 条 → %s 个事件（可用三元组覆盖 %.1f%%，降级 %s 条）",
        len(items),
        len(events),
        stats.get("coverage", 0) * 100,
        stats.get("items_degraded", 0),
    )
    return TripleEventResult(events=events, stats=stats)


def _assemble_event(
    cluster: TripleCluster,
    members: list[Item],
    *,
    evidence_fn: Callable[[list[Item]], Any],
    merge_labels_fn: Callable[[list[Item], Any], Any],
    latest_tier_fn: Callable[[list[Item]], int],
    parse_time_fn: Callable[[str], Any],
    clean_text_fn: Callable[[str], str],
    title_subject: str,
) -> Event:
    evidence = evidence_fn(members)
    labels = merge_labels_fn(members, evidence)
    labels.confidence["fact_consistency"] = evidence.fact_consistency
    representative = next(
        (item for item in members if item.item_id == cluster.representative_item_id), members[0]
    )
    published = [
        parsed for parsed in (parse_time_fn(item.published_at) for item in members) if parsed
    ]
    summary = representative.summary or clean_text_fn(representative.full_text)[:240]
    event = Event(
        event_id=make_event_id([item.item_id for item in members]),
        representative_title=cluster.representative_title or representative.title,
        summary=summary,
        item_ids=sorted(item.item_id for item in members),
        source_count=evidence.source_count,
        independent_sources=evidence.independent_sources,
        first_seen_at=min(published).isoformat() if published else utc_now_iso(),
        last_update_at=max(published).isoformat() if published else utc_now_iso(),
        continuity_id="",
        sequence=1,
        is_update=False,
        labels=labels,
        source_categories=sorted({str(item.category or "news") for item in members}),
        best_source_tier=latest_tier_fn(members),
        evidence_score=evidence.score,
        momentum_growth=evidence.momentum_growth,
        reappeared=False,
        covered_before=False,
    )
    # 三元组出处挂到标签元数据里：Event 不为此加正式字段，A/B 对比时从 label_evidence 读
    if cluster.key:
        labels.label_evidence.setdefault("triple_key", []).append("|".join(cluster.key))
    labels.label_evidence.setdefault("cluster_mode", []).append("triples")
    if cluster.degraded:
        labels.label_evidence.setdefault("cluster_degraded", []).append("1")
    if title_subject:
        labels.label_evidence.setdefault("title_subject", []).append(title_subject)
    return event


def build_triple_events_from_ocean(
    items: list[Item],
    *,
    labeled: dict[str, Any],
    config: dict[str, Any],
    evidence_fn: Callable[[list[Item]], Any],
    merge_labels_fn: Callable[[list[Item], Any], Any],
    latest_tier_fn: Callable[[list[Item]], int],
    parse_time_fn: Callable[[str], Any],
    clean_text_fn: Callable[[str], str],
) -> tuple[list[Event], dict[str, Any]]:
    """注册表入口：把 ``ocean`` 注入的能力转交给 ``build_triple_events``。

    ``labeled`` 只为签名对齐（``ocean`` 侧已经有条目级标签，这里用不上——
    事件级标签由 ``merge_labels_fn`` 现算）。
    """
    del labeled
    result = build_triple_events(
        items,
        evidence_fn=evidence_fn,
        merge_labels_fn=merge_labels_fn,
        latest_tier_fn=latest_tier_fn,
        parse_time_fn=parse_time_fn,
        clean_text_fn=clean_text_fn,
        config=config,
    )
    return list(result.events), result.stats


# 模块被 import 时即完成注册（方向 kg → ocean，符合分层）
register_former("triples", build_triple_events_from_ocean)

__all__ = ["TripleEventResult", "build_triple_events", "build_triple_events_from_ocean"]
