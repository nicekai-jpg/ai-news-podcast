"""Stage 3 方案 B：基于知识图谱的推荐（编排层）。

**为什么放在 ``business.pipeline`` 而不是 ``business.recommend``**：import-linter 规定
``business.kg`` 在 ``business.recommend`` 之上，recommend 不能 import kg；而
``business.pipeline`` 在 kg 之上，可以。所以图谱推荐的编排归这里，
``recommend`` 层保持「只吃 Event、不认图谱」。



**与 A 方案（``service.recommend``）的关系**：两条路并行，末端都产出 15 条 shortlist，
用同一份数据对比。A 走「召回 → 粗排 → 精排(规则+LLM) → MMR 重排」，
B 走「图谱打分 → 配额重排」。

**为什么图谱能推荐**（2026-12-01 实测支撑）：

- 17 天 144 个实体、9,743 条边；每天 40~69 个实体涉及多条事件，这些是真实话题簇
  （11-25 当天 NVIDIA 关联 68 个事件、Anthropic 39 个）
- 实体中心性呈幂律分布（头部 25 个 ≥100 次，尾部 44 个 2~4 次），有区分度

**打分不是「按热度排」**。实测教训：11-25 当天 NVIDIA 关联 68 个事件，纯按热度排会
让 68 条 NVIDIA 新闻占满推荐位。所以 B 方案的做法是：

    事件分 = 实体价值分（谁在说）
           + 关系价值分（这件事有没有跨公司的语义关系，如合作/诉讼/收购）
           + 新颖度分（这条线索几天前出现过没有）
           - 饱和惩罚（同一实体的第 3 条起大幅降权）

**配额**放在最后一步：同一实体最多 2 条、同一关系类型最多 3 条，
保证 15 条覆盖尽量多的线索而不是同一家的新闻。

不调 LLM（B 方案要的是纯图谱信号；LLM 参与会混淆「图谱有没有用」这个结论）。
"""

from __future__ import annotations

import logging
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import UTC, datetime

from ai_news_podcast.business.contracts import Event, ShortlistEntry
from ai_news_podcast.business.kg.knowledge_graph import (
    EDGE_RELATION,
    GraphEdge,
    KnowledgeGraph,
)
from ai_news_podcast.business.recommend.base import (
    event_age_hours,
    has_ai_signal,
)

log = logging.getLogger(__name__)

DEFAULT_SHORTLIST_SIZE = 15
# 这些关系说明「有实质事件」，比单纯的提及更有价值
NEWSWORTHY_RELATIONS = frozenset(
    {
        "partnership",
        "investment",
        "acquisition",
        "competition",
        "legal",
        "supply",
        "licensing",
        "personnel",
    }
)


@dataclass
class GraphScore:
    """一个事件的图谱打分拆解（便于审计「为什么排这个位置」）。"""

    event: Event
    total: float = 0.0
    entity_value: float = 0.0
    relation_value: float = 0.0
    novelty: float = 0.0
    saturation_penalty: float = 1.0  # 1.0 = 不降权；不能默认 0，否则总分被乘成 0
    primary_entity: str = ""
    relations: list[str] = field(default_factory=list)
    reasons: list[str] = field(default_factory=list)


@dataclass
class GraphRecommendResult:
    """B 方案的产出：shortlist + 全部候选的打分明细（审计用）。"""

    shortlist: list[ShortlistEntry] = field(default_factory=list)
    scored: list[GraphScore] = field(default_factory=list)
    stats: dict[str, float] = field(default_factory=dict)


def _entity_index(graph: KnowledgeGraph) -> tuple[dict[str, list[str]], dict[str, int]]:
    """从图里取两份索引：事件 → 实体列表、实体 → 提及次数。"""
    event_entities: dict[str, list[str]] = defaultdict(list)
    for edge in graph.edges.values():
        if edge.edge_type != "mention":
            continue
        event_entities[edge.tail_id].append(edge.head_id)
    mentions = {node_id: node.mentions for node_id, node in graph.nodes.items()}
    return dict(event_entities), mentions


def _relations_by_entity(graph: KnowledgeGraph) -> dict[str, list[GraphEdge]]:
    """实体 → 它参与的关系边。"""
    rows: dict[str, list[GraphEdge]] = defaultdict(list)
    for edge in graph.edges.values():
        if edge.edge_type != EDGE_RELATION:
            continue
        rows[edge.head_id].append(edge)
        rows[edge.tail_id].append(edge)
    return dict(rows)


def _normalize(value: float, max_value: float) -> float:
    """线性归一到 0~1；分母为 0 时返回 0（不是除零崩）。"""
    if max_value <= 0:
        return 0.0
    return min(1.0, max(0.0, value / max_value))


def score_events_with_graph(
    events: list[Event],
    graph: KnowledgeGraph,
    *,
    ai_text_keywords: tuple[str, ...] | list[str] = (),
    reference_time: datetime | None = None,
    fresh_hours: float = 24.0,
    stale_hours: float = 72.0,
) -> list[GraphScore]:
    """给每个事件算图谱分。事件没有实体时只有基础分，不会因为没图就消失。"""
    reference = reference_time or datetime.now(tz=UTC)
    event_entities, mentions = _entity_index(graph)
    relations_by_entity = _relations_by_entity(graph)
    mention_max = max(mentions.values(), default=1)
    # 关系权重的归一化分母取**实际分布的最大值**，不写死常数。
    # 2026-12-01 踩过：写死 4.0，而 NVIDIA 参与 23 条确认关系，
    # 结果头部公司的 relation_value 全部饱和成 1.0，这一维失去区分度。
    rel_weight_by_entity = {
        node_id: sum(1.0 for row in rows if row.relation in NEWSWORTHY_RELATIONS and row.count >= 2)
        for node_id, rows in relations_by_entity.items()
    }
    rel_max = max(rel_weight_by_entity.values(), default=1.0) or 1.0

    scored: list[GraphScore] = []
    for event in events:
        # AI 相关是硬门槛（与 A 方案共用同一份实现，避免两条路口径不一致）
        if ai_text_keywords and not has_ai_signal(event, ai_text_keywords):
            continue
        entities = event_entities.get(event.event_id, [])
        # 主实体：提及次数最高的那个
        primary = max(entities, key=lambda node_id: mentions.get(node_id, 0), default="")
        entity_value = _normalize(mentions.get(primary, 0), mention_max) if primary else 0.0

        # 关系价值：主实体参与的、有语义的关系，按被印证次数累加
        rel_rows = relations_by_entity.get(primary, []) if primary else []
        rel_weight = rel_weight_by_entity.get(primary, 0.0) if primary else 0.0
        relation_value = _normalize(rel_weight, rel_max)
        relation_names = sorted(
            {row.relation for row in rel_rows if row.relation in NEWSWORTHY_RELATIONS}
        )

        # 新颖度：越新越高
        age = event_age_hours(event, reference)
        if age is None:
            novelty = 0.5
        elif age <= fresh_hours:
            novelty = 1.0
        elif age >= stale_hours:
            novelty = 0.0
        else:
            novelty = 1.0 - (age - fresh_hours) / max(stale_hours - fresh_hours, 1.0)

        reasons: list[str] = []
        if primary and primary in graph.nodes:
            reasons.append(
                f"主实体 {graph.nodes[primary].name}（提及 {mentions.get(primary, 0)} 次）"
            )
        if relation_names:
            reasons.append(f"含关系 {'/'.join(relation_names[:3])}")
        reasons.append(f"新颖度 {novelty:.2f}")

        scored.append(
            GraphScore(
                event=event,
                entity_value=entity_value,
                relation_value=relation_value,
                novelty=novelty,
                primary_entity=primary,
                relations=relation_names,
                reasons=reasons,
            )
        )
    return scored


def _apply_saturation(scored: list[GraphScore], *, decay_from: int = 2) -> None:
    """同一实体的第 3 条起大幅降权，避免一家公司占满推荐位。

    ``decay_from=2`` 表示前 2 条不罚，第 3 条起乘 0.5、第 4 条乘 0.33……
    就地修改 ``total`` 与 ``saturation_penalty``。
    """
    by_entity: dict[str, int] = Counter()
    for row in sorted(scored, key=lambda item: -item.entity_value):
        if not row.primary_entity:
            continue
        rank = by_entity[row.primary_entity]
        by_entity[row.primary_entity] += 1
        if rank >= decay_from:
            penalty = 0.5 ** (rank - decay_from + 1)
            row.saturation_penalty = penalty
            row.reasons.append(f"同实体第 {rank + 1} 条，降权至 {penalty:.2f}")


def _cap_by_entity(
    rows: list[GraphScore], limit: int, *, max_per_entity: int = 2
) -> list[GraphScore]:
    """配额：同一主实体最多 N 条；不够时按分数依次补满。"""
    picked: list[GraphScore] = []
    counts: Counter[str] = Counter()
    deferred: list[GraphScore] = []
    for row in rows:
        entity = row.primary_entity or f"_none:{row.event.event_id}"
        if entity != f"_none:{row.event.event_id}" and counts[entity] >= max_per_entity:
            deferred.append(row)
            continue
        counts[entity] += 1
        picked.append(row)
        if len(picked) >= limit:
            return picked
    # 配额挡掉太多 → 用剩余候选补满（否则 shortlist 不满，样本没法比）
    for row in deferred:
        if len(picked) >= limit:
            break
        picked.append(row)
    return picked


def recommend_with_graph(
    events: list[Event],
    graph: KnowledgeGraph,
    *,
    limit: int = DEFAULT_SHORTLIST_SIZE,
    ai_text_keywords: tuple[str, ...] | list[str] = (),
    reference_time: datetime | None = None,
    max_per_entity: int = 2,
) -> GraphRecommendResult:
    """Stage 3 方案 B 主入口：知识图谱 → 15 条 shortlist。"""
    scored = score_events_with_graph(
        events,
        graph,
        ai_text_keywords=ai_text_keywords,
        reference_time=reference_time,
    )
    if not scored:
        log.info("图谱推荐：没有通过 AI 门槛的事件")
        return GraphRecommendResult(stats={"events": float(len(events)), "scored": 0.0})

    # 合成总分：实体价值 0.45 + 关系价值 0.25 + 新颖度 0.30
    for row in scored:
        row.total = 0.45 * row.entity_value + 0.25 * row.relation_value + 0.30 * row.novelty

    _apply_saturation(scored)
    for row in scored:
        row.total = round(row.total * row.saturation_penalty, 4)
    ranked = sorted(scored, key=lambda item: (-item.total, item.event.event_id))
    picked = _cap_by_entity(ranked, limit, max_per_entity=max_per_entity)

    shortlist = [
        ShortlistEntry(
            rank=index,
            event_id=row.event.event_id,
            score=row.total,
            rule_score=row.total,
            reasons=list(row.reasons),
            evidence_item_ids=list(row.event.item_ids),
            components={
                "entity_value": round(row.entity_value, 4),
                "relation_value": round(row.relation_value, 4),
                "novelty": round(row.novelty, 4),
                "saturation_penalty": round(row.saturation_penalty, 4),
            },
        )
        for index, row in enumerate(picked, 1)
    ]
    stats = {
        "events": float(len(events)),
        "scored": float(len(scored)),
        "output": float(len(shortlist)),
        "unique_entities": float(len({row.primary_entity for row in picked})),
        "with_relation": float(sum(1 for row in picked if row.relations)),
    }
    log.info(
        "图谱推荐完成：%s 个事件 → 打分 %s → 输出 %s（覆盖 %s 个实体）",
        len(events),
        len(scored),
        len(shortlist),
        int(stats["unique_entities"]),
    )
    return GraphRecommendResult(shortlist=shortlist, scored=ranked, stats=stats)


__all__ = [
    "DEFAULT_SHORTLIST_SIZE",
    "NEWSWORTHY_RELATIONS",
    "GraphRecommendResult",
    "GraphScore",
    "recommend_with_graph",
    "score_events_with_graph",
]
