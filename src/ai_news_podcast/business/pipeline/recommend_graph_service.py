"""Stage 3 方案 B：基于知识图谱的**传播扩散**推荐。

**为什么放在 ``business.pipeline`` 而不是 ``business.recommend``**：import-linter 规定
``business.kg`` 在 ``business.recommend`` 之上，recommend 不能 import kg；而
``business.pipeline`` 在 kg 之上，可以。所以图谱推荐的编排归这里，
``recommend`` 层保持「只吃 Event、不认图谱」。

---

## 旧做法（v1，已废弃）

v1 是「查图谱算分量」：读主实体的提及次数、关系数，加权求和后排序。
本质仍是**给单个事件孤立打分**，图谱只当查找表用，没有用到「图」这个结构。
后果是垃圾内容也能上榜——`langchain-tests==1.2.0` 挂在 langchain 节点下，
实体热度不低，于是进了前 15。

## 现做法（v2）：图上传播

图里真正有价值的是**结构**：哪一片区域被多条线索同时指向。所以改成：

    ① 播种   今天的事件里挑出「近期热度高」的当种子
    ② 传播   每个种子沿实体边扩散 3 跳
              关系边（合作/诉讼/收购/投资/供应…）衰减 0.55
              共现边（同篇被提到）              衰减 0.25
    ③ 累加   每个事件收到的分 = 所有路径贡献之和 × 多路径加成
    ④ 排序   按累加分取 top N，再按实体配额去重

**与 v1 的本质差别**：v1 问「这个事件挂的实体热不热」，v2 问
「这个事件在图里被多少条路径同时指向」。后者才用到了图的结构。

**播种口径**：用**最近 3 天**的提及次数，不是全图累计。
全图累计会让 NVIDIA 永久霸榜（17 天 4233 次），种子永远是那几家公司。

不调 LLM：B 方案要的是纯图谱信号，掺 LLM 会混淆「图谱有没有用」这个结论。
"""

from __future__ import annotations

import logging
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import UTC, datetime

from ai_news_podcast.business.contracts import Event, ShortlistEntry
from ai_news_podcast.business.kg.knowledge_graph import (
    EDGE_COOCCUR,
    EDGE_MENTION,
    EDGE_RELATION,
    KnowledgeGraph,
)
from ai_news_podcast.business.recommend.base import event_age_hours, has_ai_signal

log = logging.getLogger(__name__)

DEFAULT_SHORTLIST_SIZE = 15

# 关系边里哪些「说明了实质事件」——这些边传播时衰减更小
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

# 传播参数（集中在这里，便于调参时一眼看全）
PROPAGATION_HOPS = 3
RELATION_DECAY = 0.55
COOCCUR_DECAY = 0.25
MULTI_PATH_BONUS = 1.5  # 被 N 条路径触达时乘 (1 + (N-1) × bonus)
MIN_PROPAGATED = 0.01  # 低于此分值不再继续扩散，避免尾部分数无穷累加
SEED_LOOKBACK_DAYS = 3  # 播种用最近 N 天的提及次数
MAX_SEEDS = 60
# 单个种子一次传播最多访问的实体数（防止图稠密时 O(N²)）
MAX_ENTITIES_PER_SEED = 400


@dataclass
class PropagationScore:
    """一个事件在传播中收到的分数与来源（审计用）。"""

    event: Event
    total: float = 0.0
    paths: int = 0
    direct: float = 0.0  # 种子自身得分
    propagated: float = 0.0  # 从他处传播来的得分
    entities: list[str] = field(default_factory=list)
    reasons: list[str] = field(default_factory=list)


@dataclass
class GraphRecommendResult:
    shortlist: list[ShortlistEntry] = field(default_factory=list)
    scored: list[PropagationScore] = field(default_factory=list)
    stats: dict[str, float] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# 图索引
# ---------------------------------------------------------------------------


@dataclass
class GraphIndex:
    """一次推荐要用的三份索引，建一次复用。"""

    entity_edges: dict[str, set[str]]  # 实体 → 关联实体（关系边 + 共现边）
    entity_events: dict[str, set[str]]  # 实体 → 事件
    event_entities: dict[str, set[str]]  # 事件 → 实体
    recent_events: set[str]  # 最近 N 天出现过的事件
    recent_entities: set[str]  # 最近 N 天出现过的实体


def build_index(graph: KnowledgeGraph, *, recent_days: int = SEED_LOOKBACK_DAYS) -> GraphIndex:
    """建三份索引 + 近期集合。只保留最近 N 天相关的节点参与传播。"""
    days = sorted({edge.day for edge in graph.edges.values() if edge.day})
    recent_day_set = set(days[-recent_days:]) if days else set()

    entity_edges: dict[str, set[str]] = defaultdict(set)
    entity_events: dict[str, set[str]] = defaultdict(set)
    event_entities: dict[str, set[str]] = defaultdict(set)
    recent_events: set[str] = set()
    recent_entities: set[str] = set()

    for edge in graph.edges.values():
        if edge.edge_type == EDGE_MENTION:
            entity_events[edge.head_id].add(edge.tail_id)
            event_entities[edge.tail_id].add(edge.head_id)
            if edge.day in recent_day_set:
                recent_events.add(edge.tail_id)
                recent_entities.add(edge.head_id)
        elif edge.edge_type in (EDGE_RELATION, EDGE_COOCCUR):
            entity_edges[edge.head_id].add(edge.tail_id)
            entity_edges[edge.tail_id].add(edge.head_id)
            if edge.day in recent_day_set:
                recent_entities.add(edge.head_id)
                recent_entities.add(edge.tail_id)

    return GraphIndex(
        entity_edges=dict(entity_edges),
        entity_events=dict(entity_events),
        event_entities=dict(event_entities),
        recent_events=recent_events,
        recent_entities=recent_entities,
    )


def _relation_edges(graph: KnowledgeGraph) -> dict[frozenset[str], int]:
    """两实体之间有没有被印证的关系边：{实体对: 最大 count}。"""
    rows: dict[frozenset[str], int] = {}
    for edge in graph.edges.values():
        if edge.edge_type != EDGE_RELATION or edge.relation not in NEWSWORTHY_RELATIONS:
            continue
        pair = frozenset((edge.head_id, edge.tail_id))
        rows[pair] = max(rows.get(pair, 0), edge.count)
    return rows


# ---------------------------------------------------------------------------
# 播种
# ---------------------------------------------------------------------------


def _entity_heat(index: GraphIndex) -> dict[str, float]:
    """实体在**最近几天**的提及次数，用于播种。

    不用全图累计 mentions：NVIDIA 17 天累计 4233 次，任何时刻都霸榜，
    种子永远是那几家公司，等于没播种。
    """
    heat: Counter[str] = Counter()
    for entity_id, events in index.entity_events.items():
        if entity_id in index.recent_entities:
            heat[entity_id] = float(len(events))
    return dict(heat)


def _pick_seeds(
    events: list[Event],
    index: GraphIndex,
    heat: dict[str, float],
    *,
    reference_time: datetime,
) -> list[tuple[Event, float]]:
    """播种：实体近期热度 × 事件新鲜度，取前 ``MAX_SEEDS``。"""
    rows: list[tuple[Event, float]] = []
    for event in events:
        entities = index.event_entities.get(event.event_id, set())
        if not entities:
            continue
        best_heat = max((heat.get(node_id, 0.0) for node_id in entities), default=0.0)
        if best_heat <= 0:
            continue
        age = event_age_hours(event, reference_time)
        freshness = 1.0 if age is None or age <= 24 else max(0.0, 1.0 - (age - 24) / 48)
        rows.append((event, best_heat * (0.5 + 0.5 * freshness)))
    rows.sort(key=lambda item: (-item[1], item[0].event_id))
    return rows[:MAX_SEEDS]


# ---------------------------------------------------------------------------
# 传播
# ---------------------------------------------------------------------------


def _propagate_from_seed(
    seed_entities: set[str],
    seed_score: float,
    index: GraphIndex,
    relations: dict[frozenset[str], int],
    known_events: set[str],
) -> dict[str, float]:
    """一个种子 → {被传播到的事件: 分值}。"""
    reached: dict[str, float] = defaultdict(float)
    visited: set[str] = set(seed_entities)
    frontier: list[tuple[str, float]] = [(entity_id, seed_score) for entity_id in seed_entities]
    expanded = 0

    for _hop in range(PROPAGATION_HOPS):
        next_frontier: list[tuple[str, float]] = []
        for entity_id, score in frontier:
            for neighbor in index.entity_edges.get(entity_id, ()):
                if neighbor in visited:
                    continue
                visited.add(neighbor)
                expanded += 1
                if expanded > MAX_ENTITIES_PER_SEED:
                    return dict(reached)
                # 有语义关系走关系衰减，否则按共现衰减
                has_relation = relations.get(frozenset((entity_id, neighbor)), 0) >= 2
                next_score = score * (RELATION_DECAY if has_relation else COOCCUR_DECAY)
                if next_score < MIN_PROPAGATED:
                    continue
                next_frontier.append((neighbor, next_score))
                # 邻居实体上的「近期事件」收款
                for event_id in index.entity_events.get(neighbor, ()):
                    if event_id in known_events and event_id in index.recent_events:
                        reached[event_id] += next_score
        frontier = next_frontier
        if not frontier:
            break
    return dict(reached)


def _propagate(
    seeds: list[tuple[Event, float]],
    index: GraphIndex,
    relations: dict[frozenset[str], int],
    known_events: set[str],
) -> tuple[dict[str, float], dict[str, int], dict[str, float]]:
    """全部种子传播一遍。

    返回 (事件→传播分, 事件→路径数, 种子事件→直接分)。
    路径数统计「有多少个不同种子能到达这个事件」：被越多种子触达，
    说明这个事件处在越密集的线索交汇处。
    """
    propagated: dict[str, float] = defaultdict(float)
    paths: dict[str, set[str]] = defaultdict(set)
    direct: dict[str, float] = {}

    for seed_event, seed_score in seeds:
        seed_id = seed_event.event_id
        direct[seed_id] = seed_score
        seed_entities = index.event_entities.get(seed_id, set())
        if not seed_entities:
            continue
        reached = _propagate_from_seed(seed_entities, seed_score, index, relations, known_events)
        for event_id, score in reached.items():
            if event_id == seed_id:
                continue
            propagated[event_id] += score
            paths[event_id].add(seed_id)

    return dict(propagated), {key: len(value) for key, value in paths.items()}, direct


# ---------------------------------------------------------------------------
# 主入口
# ---------------------------------------------------------------------------


def _cap_by_entity(
    rows: list[PropagationScore], limit: int, *, max_per_entity: int = 2
) -> list[PropagationScore]:
    """配额：同一主实体最多 N 条；挡太多时按分数补满（否则 A/B 没法比）。"""
    picked: list[PropagationScore] = []
    counts: Counter[str] = Counter()
    deferred: list[PropagationScore] = []
    for row in rows:
        primary = row.entities[0] if row.entities else ""
        if primary and counts[primary] >= max_per_entity:
            deferred.append(row)
            continue
        if primary:
            counts[primary] += 1
        picked.append(row)
        if len(picked) >= limit:
            return picked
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
    """Stage 3 方案 B：知识图谱传播扩散 → 15 条 shortlist。"""
    reference = reference_time or datetime.now(tz=UTC)
    eligible = [
        event for event in events if not ai_text_keywords or has_ai_signal(event, ai_text_keywords)
    ]
    if not eligible:
        log.info("图谱推荐：没有通过 AI 门槛的事件")
        return GraphRecommendResult(stats={"events": float(len(events)), "eligible": 0.0})

    index = build_index(graph)
    heat = _entity_heat(index)
    seeds = _pick_seeds(eligible, index, heat, reference_time=reference)
    known_events = {event.event_id for event in eligible}
    propagated, paths, direct = _propagate(seeds, index, _relation_edges(graph), known_events)

    scored: list[PropagationScore] = []
    for event in eligible:
        event_id = event.event_id
        direct_score = direct.get(event_id, 0.0)
        propagated_score = propagated.get(event_id, 0.0)
        if direct_score <= 0 and propagated_score <= 0:
            continue
        path_count = paths.get(event_id, 0) + (1 if direct_score > 0 else 0)
        bonus = 1.0 + max(0, path_count - 1) * MULTI_PATH_BONUS
        total = (direct_score + propagated_score) * bonus
        reasons: list[str] = []
        if direct_score > 0:
            reasons.append(f"种子（近期热度 {direct_score:.1f}）")
        if propagated_score > 0:
            reasons.append(f"从 {paths.get(event_id, 0)} 个种子传播到达")
        scored.append(
            PropagationScore(
                event=event,
                total=round(total, 4),
                paths=path_count,
                direct=round(direct_score, 4),
                propagated=round(propagated_score, 4),
                entities=sorted(index.event_entities.get(event_id, set())),
                reasons=reasons,
            )
        )

    ranked = sorted(scored, key=lambda row: (-row.total, row.event.event_id))
    picked = _cap_by_entity(ranked, limit, max_per_entity=max_per_entity)
    shortlist = [
        ShortlistEntry(
            rank=index_rank,
            event_id=row.event.event_id,
            score=row.total,
            rule_score=row.total,
            reasons=list(row.reasons),
            evidence_item_ids=list(row.event.item_ids),
            components={
                "direct": row.direct,
                "propagated": row.propagated,
                "paths": float(row.paths),
            },
        )
        for index_rank, row in enumerate(picked, 1)
    ]
    stats = {
        "events": float(len(eligible)),
        "seeds": float(len(seeds)),
        "scored": float(len(scored)),
        "output": float(len(shortlist)),
        "with_propagation": float(sum(1 for row in picked if row.propagated > 0)),
    }
    log.info(
        "图传播推荐：%s 事件 → 播种 %s → 打分 %s → 输出 %s（其中传播到达 %s 条）",
        len(eligible),
        len(seeds),
        len(scored),
        len(shortlist),
        int(stats["with_propagation"]),
    )
    return GraphRecommendResult(shortlist=shortlist, scored=ranked, stats=stats)


__all__ = [
    "COOCCUR_DECAY",
    "DEFAULT_SHORTLIST_SIZE",
    "MULTI_PATH_BONUS",
    "NEWSWORTHY_RELATIONS",
    "PROPAGATION_HOPS",
    "RELATION_DECAY",
    "GraphIndex",
    "GraphRecommendResult",
    "PropagationScore",
    "build_index",
    "recommend_with_graph",
]
