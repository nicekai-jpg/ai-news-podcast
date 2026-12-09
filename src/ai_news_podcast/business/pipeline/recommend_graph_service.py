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
from datetime import UTC, datetime, timedelta
from typing import Any

import networkx as nx

from ai_news_podcast.business.contracts import Event, ShortlistEntry
from ai_news_podcast.business.kg.knowledge_graph import (
    EDGE_COOCCUR,
    EDGE_MENTION,
    EDGE_RELATION,
    TAXONOMY_PREFIX,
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
#
# 2026-12-01 踩过的坑：v2 初版用「BFS 累加 + 多路径加成」，分数爆炸——
# 一天的头名事件总分 1966 万，propagated 单项 21.9 万，且 60 个种子全部触达每一条，
# 排序彻底退化成噪声。根因是图太稠（136 实体 / 138 边，度数中位 17），
# 3 跳后所有实体互相可达，累加只会趋向均匀。
# 改成 Personalized PageRank：每轮归一化，天然收敛且不会爆炸。
PPR_ALPHA = 0.85  # 继续传播的概率；0.15 回到种子分布
PPR_ITERATIONS = 100  # 传给 networkx 的 max_iter（它默认 100）
PPR_TOLERANCE = 1e-6
RELATION_WEIGHT = 3.0  # 关系边在随机游走里的权重（共现边记 1.0）
# 共现边门槛：同篇出现几次才算「有实质关联」。
# 2026-12-01 实测：共现边 1581 条、count>=3 的 874 条，几乎把图连成完全图，
# PPR 在完全图上必然均匀分布（所有事件同分 0.11）。只保留 count>=3 后图变稀疏，
# 传播才有区分度。
MIN_COOCCUR_COUNT = 3
SEED_LOOKBACK_DAYS = 3  # 播种用最近 N 天的提及次数
MAX_SEEDS = 60
FRESH_HOURS = 24.0  # 一天内不衰减
STALE_HOURS = 72.0  # 超过 72 小时直接出局
MAX_SEEDS_PER_ENTITY = 3  # 单个实体最多贡献几个种子，防止种子扎堆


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


def _index_edge(
    edge: Any,
    index_data: dict[str, Any],
    *,
    recent_day_set: set[str],
    min_cooccur: int,
    relation_min_days: int,
    cooccur_by_days: bool,
) -> None:
    entity_edges = index_data["entity_edges"]
    entity_events = index_data["entity_events"]
    event_entities = index_data["event_entities"]
    recent_events = index_data["recent_events"]
    recent_entities = index_data["recent_entities"]
    if edge.edge_type == EDGE_MENTION:
        entity_events[edge.head_id].add(edge.tail_id)
        event_entities[edge.tail_id].add(edge.head_id)
        if edge.day in recent_day_set:
            recent_events.add(edge.tail_id)
            recent_entities.add(edge.head_id)
        return
    if edge.edge_type == EDGE_RELATION:
        if (
            relation_min_days
            and len(edge.days or ()) < relation_min_days
            and edge.count < relation_min_days
        ):
            return
        if edge.relation not in NEWSWORTHY_RELATIONS:
            return
    elif edge.edge_type == EDGE_COOCCUR:
        evidence = len(edge.days) if (cooccur_by_days and edge.days) else edge.count
        if evidence < min_cooccur:
            return
    else:
        return
    entity_edges[edge.head_id].add(edge.tail_id)
    entity_edges[edge.tail_id].add(edge.head_id)
    if edge.day in recent_day_set:
        recent_entities.add(edge.head_id)
        recent_entities.add(edge.tail_id)


def build_index(
    graph: KnowledgeGraph,
    *,
    recent_days: int = SEED_LOOKBACK_DAYS,
    as_of: str = "",
    min_cooccur: int = MIN_COOCCUR_COUNT,
    relation_min_days: int = 0,
    cooccur_by_days: bool = False,
) -> GraphIndex:
    """建三份索引 + 近期集合。只保留「截至 as_of 的最近 N 天」参与传播。

    **as_of 不能省略**（2026-12-02 踩过的严重 bug）：早先窗口取的是
    ``days[-recent_days:]``，也就是**图里最新的那几天**。图是跨天累积的，
    跑 11-27 那天时图里已经有 12-02 的数据，于是「最近 3 天」= 11-30 ~ 12-02，
    推荐结果全是**未来日期**的新闻——三天的 A/B 对比因此全部作废。

    正确做法：以推荐当天的日期为锚点，窗口往后倒推 N 天；
    图里晚于 as_of 的边一律不参与（那是「未来」，推荐时不可能知道）。

    ``relation_min_days`` / ``cooccur_by_days`` 是实验开关，默认关，生产行为不变。
    """
    # 窗口按**日期**倒推 N 天，不是「图里有数据的最后 N 个日期」——
    # 后者在图中间断档时（如只有 11-20 和 11-26/27）会把 11-20 也当成「最近」。
    if as_of:
        try:
            anchor = datetime.strptime(as_of[:10], "%Y-%m-%d").replace(tzinfo=UTC)
            recent_day_set = {
                (anchor - timedelta(days=offset)).strftime("%Y-%m-%d")
                for offset in range(recent_days)
            }
        except ValueError:
            recent_day_set = set()
    else:
        days = sorted({edge.day for edge in graph.edges.values() if edge.day})
        recent_day_set = set(days[-recent_days:]) if days else set()

    entity_edges: dict[str, set[str]] = defaultdict(set)
    entity_events: dict[str, set[str]] = defaultdict(set)
    event_entities: dict[str, set[str]] = defaultdict(set)
    recent_events: set[str] = set()
    recent_entities: set[str] = set()

    data = {
        "entity_edges": entity_edges,
        "entity_events": entity_events,
        "event_entities": event_entities,
        "recent_events": recent_events,
        "recent_entities": recent_entities,
    }
    for edge in graph.edges.values():
        # 未来日期的边不参与：推荐 11-27 时不该看到 12-02 的新闻
        if as_of and edge.day and edge.day > as_of:
            continue
        _index_edge(
            edge,
            data,
            recent_day_set=recent_day_set,
            min_cooccur=min_cooccur,
            relation_min_days=relation_min_days,
            cooccur_by_days=cooccur_by_days,
        )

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


def _entity_heat(index: GraphIndex, *, recent_only: bool = False) -> dict[str, float]:
    """实体的提及次数，用于播种。

    默认口径（``recent_only=False``）是注释里说了但代码没做到的「全图累计事件数」，
    保留它是为了不破坏现有评测的可比性；``recent_only=True`` 才是注释声称的
    「最近几天提及次数」——只数窗口内事件，避免 NVIDIA 这类长期热实体永久霸榜。
    """
    heat: Counter[str] = Counter()
    for entity_id, events in index.entity_events.items():
        if entity_id not in index.recent_entities:
            continue
        heat[entity_id] = float(len(events & index.recent_events) if recent_only else len(events))
    return dict(heat)


def _freshness_factor(event: Event, reference: datetime) -> float:
    """时效因子：一天内 1.0，之后线性下降，超过 ``STALE_HOURS`` 直接归零。

    用 ``first_seen_at``（首次出现）而不是 ``last_update_at``：
    旧闻被聚合站重新编辑会刷新 last_update，但事件本身仍是旧的。
    """
    age = event_age_hours(event, reference)
    if age is None:
        return 1.0
    if age <= FRESH_HOURS:
        return 1.0
    if age >= STALE_HOURS:
        return 0.0
    return 1.0 - (age - FRESH_HOURS) / (STALE_HOURS - FRESH_HOURS)


def _pick_seeds(
    events: list[Event],
    index: GraphIndex,
    heat: dict[str, float],
    *,
    reference_time: datetime,
    max_seeds: int = MAX_SEEDS,
    max_per_entity: int = MAX_SEEDS_PER_ENTITY,
) -> list[tuple[Event, float]]:
    """播种：实体近期热度 × 事件新鲜度，取前 ``MAX_SEEDS``。

    **每个实体最多贡献 ``MAX_SEEDS_PER_ENTITY`` 个种子**。
    2026-12-01 实测：不限制时 60 个种子里大量挂在 nvidia / 黄仁勋上，
    PPR 把分全给这两三个实体，挂它们的事件全都同分（0.12），排序退化。
    限制后种子覆盖更多实体，PPR 的个性化分布才有形状。
    """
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

    picked: list[tuple[Event, float]] = []
    per_entity: Counter[str] = Counter()
    deferred: list[tuple[Event, float]] = []
    for event, score in rows:
        entities = index.event_entities.get(event.event_id, set())
        primary = max(entities, key=lambda node_id: heat.get(node_id, 0.0))
        if per_entity[primary] >= max_per_entity:
            deferred.append((event, score))
            continue
        per_entity[primary] += 1
        picked.append((event, score))
        if len(picked) >= max_seeds:
            return picked
    # **不用 deferred 补满**：补满会让限流形同虚设（2026-12-01 踩过——
    # 10 条新闻全挂同一家时，限流选出 3 个、补满又塞回 7 个，等于没限）。
    # 种子少一点没关系，PPR 本来就只需要一个有个性的起始分布。
    del deferred
    return picked


# ---------------------------------------------------------------------------
# 传播
# ---------------------------------------------------------------------------


def _build_entity_graph(
    index: GraphIndex,
    relations: dict[frozenset[str], int],
    *,
    relation_weight: float = RELATION_WEIGHT,
) -> nx.Graph:
    """实体图（networkx）：关系边权重高，共现边权重 1。

    权重越高，随机游走越容易沿这类边扩散——语义关系（合作/诉讼/收购）
    应该比「同篇被提到」更能把两件事连起来。
    """
    graph = nx.Graph()
    graph.add_nodes_from(index.entity_edges)
    for entity_id, neighbors in index.entity_edges.items():
        for neighbor in neighbors:
            has_relation = relations.get(frozenset((entity_id, neighbor)), 0) >= 2
            graph.add_edge(entity_id, neighbor, weight=relation_weight if has_relation else 1.0)
    return graph


def _personalized_pagerank(
    graph: nx.Graph,
    seed_weights: dict[str, float],
    *,
    alpha: float = PPR_ALPHA,
) -> dict[str, float]:
    """Personalized PageRank，直接用 ``networkx.pagerank``。

    返回 实体 → 分值（和为 1）。不在图里的种子会被补成孤立节点——
    networkx 要求 personalization 的键是图中存在的节点，否则抛 NetworkXError。

    **2026-12-01 为什么换掉手写实现**：早先自己写了 40 行 PPR，带一个真 bug
    （孤立节点没进节点集合，只有一条事件时返回空）。PPR 是标准算法，
    networkx 的实现经过大量项目使用，没有理由自己造。
    """
    total_seed = sum(seed_weights.values()) or 1.0
    personalization = {node: weight / total_seed for node, weight in seed_weights.items()}
    # 只把种子补成孤立节点；图里已有的节点不动（networkx 会忽略非节点的 personalization）
    isolated = [node for node in personalization if node not in graph]
    work = graph.copy()
    work.add_nodes_from(isolated)
    try:
        return nx.pagerank(
            work,
            alpha=alpha,
            personalization=personalization,
            max_iter=PPR_ITERATIONS,
            tol=PPR_TOLERANCE,
            weight="weight",
        )
    except nx.PowerIterationFailedConvergence:
        # 17 天累积图上 100 次不收敛（5 天图不会）；只在失败时放宽，
        # 保证短窗口的历史评测口径不变。
        log.warning("PPR 100 次未收敛，放宽到 1000 次 / 1e-5 重跑")
        return nx.pagerank(
            work,
            alpha=alpha,
            personalization=personalization,
            max_iter=1000,
            tol=1e-5,
            weight="weight",
        )


def _seed_weights(seeds: list[tuple[Event, float]], index: GraphIndex) -> dict[str, float]:
    """把种子事件的分摊到它们涉及的实体上，作为 PPR 的个性化分布。"""
    weights: dict[str, float] = defaultdict(float)
    for event, score in seeds:
        entities = index.event_entities.get(event.event_id, set())
        if not entities:
            continue
        share = score / len(entities)
        for entity_id in entities:
            weights[entity_id] += share
    return dict(weights)


def _event_scores(
    rank: dict[str, float],
    index: GraphIndex,
    *,
    score_mode: str = "sum_sqrt",
) -> dict[str, float]:
    """实体 PPR 分 → 事件分。

    ``sum_sqrt``（现状）：实体 PPR 之和 ÷ sqrt(实体数)。求和让「跨多个实体的事件」
    得更多分，sqrt 惩罚「挂一堆弱实体」。副作用是挂 4 个大公司的事件天然压过
    只挂 1 个主体的技术新闻。

    ``max_entity``（实验开关）：只取该事件最强实体的 PPR。让「一个主体很硬的新闻」
    能和「挂了一堆泛泛实体的新闻」同台竞争；配合 ``include_taxonomy`` 使用，否则
    NVIDIA 一家独大时所有挂它的事件会拿到同分（2026-12-01 实测踩过）。
    """
    rows: dict[str, float] = {}
    for event_id, entities in index.event_entities.items():
        if event_id not in index.recent_events:
            continue
        values = [rank.get(entity_id, 0.0) for entity_id in entities]
        if not values or max(values) <= 0:
            continue
        if score_mode == "max_entity":
            rows[event_id] = max(values)
        else:
            rows[event_id] = sum(values) / max(len(values), 1) ** 0.5
    return rows


# ---------------------------------------------------------------------------
# 主入口
# ---------------------------------------------------------------------------


def _cap_by_entity(
    rows: list[PropagationScore], limit: int, *, max_per_entity: int = 2
) -> list[PropagationScore]:
    """配额：同一主实体最多 N 条，硬上限，不补满。

    旧实现把超额候选放进 deferred 再补满，配额直接失效（同一实体 3/5 条），
    和 ``_pick_seeds`` 里「不用 deferred 补满」的踩坑结论自相矛盾。
    和播种一样：宁可少输出，也不塞回同主体内容。
    """
    picked: list[PropagationScore] = []
    counts: Counter[str] = Counter()
    for row in rows:
        primary = row.entities[0] if row.entities else ""
        if primary and counts[primary] >= max_per_entity:
            continue
        if primary:
            counts[primary] += 1
        picked.append(row)
        if len(picked) >= limit:
            break
    return picked


def recommend_with_graph(
    events: list[Event],
    graph: KnowledgeGraph,
    *,
    limit: int = DEFAULT_SHORTLIST_SIZE,
    ai_text_keywords: tuple[str, ...] | list[str] = (),
    reference_time: datetime | None = None,
    max_per_entity: int = 2,
    recent_heat: bool = False,
    skip_taxonomy_seeds: bool = False,
    score_mode: str = "sum_sqrt",
    min_cooccur: int = MIN_COOCCUR_COUNT,
    relation_weight: float = RELATION_WEIGHT,
    ppr_alpha: float = PPR_ALPHA,
    max_seeds: int = MAX_SEEDS,
    max_seeds_per_entity: int = MAX_SEEDS_PER_ENTITY,
    relation_min_days: int = 0,
    cooccur_by_days: bool = False,
) -> GraphRecommendResult:
    """Stage 3 方案 B：知识图谱传播扩散 → 15 条 shortlist。

    ``recent_heat`` / ``skip_taxonomy_seeds`` / ``score_mode`` 是 A/B 实验开关，
    默认全关，生产行为不变。
    """
    reference = reference_time or datetime.now(tz=UTC)
    eligible = [
        event for event in events if not ai_text_keywords or has_ai_signal(event, ai_text_keywords)
    ]
    if not eligible:
        log.info("图谱推荐：没有通过 AI 门槛的事件")
        return GraphRecommendResult(stats={"events": float(len(events)), "eligible": 0.0})

    index = build_index(
        graph,
        as_of=reference.strftime("%Y-%m-%d"),
        min_cooccur=min_cooccur,
        relation_min_days=relation_min_days,
        cooccur_by_days=cooccur_by_days,
    )
    heat = _entity_heat(index, recent_only=recent_heat)
    if skip_taxonomy_seeds:
        heat = {node: value for node, value in heat.items() if not node.startswith(TAXONOMY_PREFIX)}
    seeds = _pick_seeds(
        eligible,
        index,
        heat,
        reference_time=reference,
        max_seeds=max_seeds,
        max_per_entity=max_seeds_per_entity,
    )
    if not seeds:
        log.info("图谱推荐：没有种子（近期无活跃实体）")
        return GraphRecommendResult(stats={"events": float(len(events)), "seeds": 0.0})

    # Personalized PageRank：种子 → 实体分布 → 沿图扩散
    entity_graph = _build_entity_graph(
        index, _relation_edges(graph), relation_weight=relation_weight
    )
    rank = _personalized_pagerank(entity_graph, _seed_weights(seeds, index), alpha=ppr_alpha)
    event_rank = _event_scores(rank, index, score_mode=score_mode)
    seed_ids = {event.event_id for event, _ in seeds}

    scored: list[PropagationScore] = []
    for event in eligible:
        event_id = event.event_id
        ppr = event_rank.get(event_id, 0.0)
        if ppr <= 0:
            continue
        # 时效衰减必须作用在**最终分**上，不能只在播种时考虑。
        # 2026-12-02 实测：一篇 11-09 的旧闻因为在 12-01 被重新编辑过，
        # first_seen 落到近期窗口内，PPR 分 0.1266 排到第 4。
        # 纯图结构看不出「这条其实是三周前的事」，只能靠时间压下去。
        freshness = _freshness_factor(event, reference)
        if freshness <= 0:
            continue
        is_seed = event_id in seed_ids
        reasons = []
        if is_seed:
            reasons.append("种子事件（近期热门实体）")
        reasons.append(f"图谱传播分 {ppr:.4f}")
        if freshness < 1.0:
            reasons.append(f"时效衰减 ×{freshness:.2f}")
        scored.append(
            PropagationScore(
                event=event,
                total=round(ppr * freshness, 6),
                paths=1 if is_seed else 0,
                direct=ppr if is_seed else 0.0,
                propagated=0.0 if is_seed else ppr,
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
    "DEFAULT_SHORTLIST_SIZE",
    "FRESH_HOURS",
    "MAX_SEEDS_PER_ENTITY",
    "MIN_COOCCUR_COUNT",
    "NEWSWORTHY_RELATIONS",
    "PPR_ALPHA",
    "RELATION_WEIGHT",
    "SEED_LOOKBACK_DAYS",
    "STALE_HOURS",
    "GraphIndex",
    "GraphRecommendResult",
    "PropagationScore",
    "build_index",
    "recommend_with_graph",
]
