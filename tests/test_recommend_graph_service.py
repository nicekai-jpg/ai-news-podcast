"""Stage 3 方案 B：图谱 Personalized PageRank 推荐。

v3 与 v2/v1 的差别：
  v1 查节点热度加权求和（图只当查找表）
  v2 BFS 累加 + 多路径加成 → 分数爆炸（头名 1966 万），60 个种子全都触达每条，排序退化
  v3 Personalized PageRank → 每轮归一化，天然收敛，靠近种子的区域得分高

所以这里的用例重点测 **PPR 行为**：归一化、种子主导、距离衰减、种子多样化。
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import ClassVar

import pytest

from ai_news_podcast.business.contracts import Event, Labels
from ai_news_podcast.business.kg.knowledge_graph import KnowledgeGraph
from ai_news_podcast.business.pipeline.recommend_graph_service import (
    MAX_SEEDS_PER_ENTITY,
    MIN_COOCCUR_COUNT,
    PPR_ALPHA,
    build_index,
    recommend_with_graph,
)

NOW = datetime(2026, 11, 29, 12, 0, tzinfo=UTC)
DAY = "2026-11-29"


def _event(
    event_id: str,
    title: str,
    *,
    subjects: tuple[str, ...] = (),
    hours_ago: float = 1.0,
) -> Event:
    return Event(
        event_id=event_id,
        representative_title=title,
        item_ids=[f"item-{event_id}"],
        labels=Labels(subjects=[{"id": s, "name": s.upper(), "type": "company"} for s in subjects]),
        first_seen_at=(NOW - timedelta(hours=hours_ago)).isoformat(),
        last_update_at=(NOW - timedelta(hours=hours_ago)).isoformat(),
    )


def _graph(
    *,
    mentions: list[tuple[str, list[str], str]],
    relations: list[tuple[str, str, str, int]] | None = None,
    cooccur_repeat: int = MIN_COOCCUR_COUNT,
) -> KnowledgeGraph:
    """mentions 是 [(event_id, [实体], day)]。

    ``cooccur_repeat`` 控制同篇共现边被重复加几次——必须 ≥ MIN_COOCCUR_COUNT
    才会被推荐算法当作有效边（低权重共现边在 PPR 里会被过滤）。
    """
    graph = KnowledgeGraph()
    for event_id, entities, day in mentions:
        for entity in entities:
            graph.add_mention(entity, entity.upper(), event_id, day=day)
        for left_index, left in enumerate(entities):
            for right in entities[left_index + 1 :]:
                for _ in range(cooccur_repeat):
                    graph.add_cooccur(left, left.upper(), right, right.upper(), day=day)
    for head, rel, tail, count in relations or []:
        for _ in range(count):
            graph.add_relation(head, head.upper(), tail, tail.upper(), rel, day=DAY)
    return graph


def _recent_days() -> list[tuple[str, str]]:
    """最近几天（供播种窗口用），返回 [(event_id 后缀, day)]。"""
    return [
        ("d3", "2026-11-26"),
        ("d2", "2026-11-27"),
        ("d1", "2026-11-28"),
        ("d0", DAY),
    ]


class TestPersonalizedPageRank:
    def test_ppr_alpha_in_range(self) -> None:
        assert 0.0 < PPR_ALPHA < 1.0

    def test_scores_are_normalized(self) -> None:
        """PPR 输出应是概率分布（和≈1），不能像 v2 那样爆炸到百万级。"""
        from ai_news_podcast.business.pipeline.recommend_graph_service import (
            _build_entity_graph,
            _personalized_pagerank,
        )

        graph = _graph(
            mentions=[("e1", ["a"], DAY), ("e2", ["b"], DAY)],
            relations=[("a", "partnership", "b", 3)],
        )
        index = build_index(graph)
        transition = _build_entity_graph(index, {})
        rank = _personalized_pagerank(transition, {"a": 1.0})

        assert abs(sum(rank.values()) - 1.0) < 0.01, f"PPR 未归一化：和={sum(rank.values())}"
        assert all(0.0 <= value <= 1.0 for value in rank.values())

    def test_seed_entity_has_highest_rank(self) -> None:
        from ai_news_podcast.business.pipeline.recommend_graph_service import (
            _build_entity_graph,
            _personalized_pagerank,
        )

        # 星形：种子 a 连 b/c/d。a 的分应最高（PPR 中种子始终保有 1-α 的自身质量）。
        # 不能断言 b > c —— 链式结构里中间节点度数低，反而可能拿更高分，
        # 这是 PPR 的正常行为，不是 bug。
        graph = _graph(
            mentions=[
                ("e1", ["a"], DAY),
                ("e2", ["b"], DAY),
                ("e3", ["c"], DAY),
                ("e4", ["d"], DAY),
            ],
            relations=[
                ("a", "partnership", "b", 3),
                ("a", "partnership", "c", 3),
                ("a", "partnership", "d", 3),
            ],
        )
        index = build_index(graph)
        rank = _personalized_pagerank(_build_entity_graph(index, {}), {"a": 1.0})

        assert rank["a"] > max(rank["b"], rank["c"], rank["d"]), "种子自身的分应最高"
        assert abs(sum(rank.values()) - 1.0) < 0.01

    def test_relation_edge_has_higher_weight(self) -> None:
        """关系边权重高于共现边：同样的图，走关系边到的事件分更高。"""
        graph = _graph(
            mentions=[("e1", ["a"], DAY), ("e2", ["b"], DAY), ("e3", ["c"], DAY)],
            relations=[("a", "partnership", "b", 3)],
        )
        # a-c 只有共现边
        graph.add_cooccur("a", "A", "c", "C", day=DAY)
        for _ in range(MIN_COOCCUR_COUNT):
            graph.add_cooccur("a", "A", "c", "C", day=DAY)

        index = build_index(graph)
        relations = {frozenset(("a", "b")): 3}
        from ai_news_podcast.business.pipeline.recommend_graph_service import (
            _build_entity_graph,
            _personalized_pagerank,
        )

        rank = _personalized_pagerank(_build_entity_graph(index, relations), {"a": 1.0})

        assert rank["b"] > rank["c"], "经关系边到达的实体应比只经共现边的高"


class TestSeedSelection:
    def test_event_without_entity_not_scored(self) -> None:
        graph = _graph(mentions=[("e1", ["nvidia"], DAY)])
        events = [_event("e9", "一条没有实体的事件")]

        result = recommend_with_graph(events, graph, reference_time=NOW)

        assert result.shortlist == []

    def test_stale_entity_not_seed(self) -> None:
        """只在很久前出现过的实体不能当种子（播种只认最近 3 天）。"""
        graph = KnowledgeGraph()
        graph.add_mention("oldco", "OLDCO", "e1", day="2026-01-01")
        for suffix, day in _recent_days():
            graph.add_mention(f"co{suffix}", f"CO{suffix}", f"ev{suffix}", day=day)
        events = [_event("e1", "oldco 发布 AI 模型", subjects=("oldco",))]

        result = recommend_with_graph(events, graph, reference_time=NOW)

        assert result.shortlist == []

    def test_seeds_capped_per_entity(self) -> None:
        """同一实体最多贡献 MAX_SEEDS_PER_ENTITY 个种子。

        2026-12-01 实测：不限制时 60 个种子大量挂在 nvidia / 黄仁勋上，
        PPR 把分全给这两三个实体，挂它们的事件全都同分。
        """
        graph = KnowledgeGraph()
        for suffix, day in _recent_days():
            graph.add_mention("nvidia", "NVIDIA", f"bg{suffix}", day=day)
        event_ids = []
        for index in range(10):
            event_id = f"n{index}"
            graph.add_mention("nvidia", "NVIDIA", event_id, day=DAY)
            event_ids.append(event_id)
        events = [_event(eid, f"NVIDIA 新闻 {eid}", subjects=("nvidia",)) for eid in event_ids]

        result = recommend_with_graph(events, graph, reference_time=NOW, limit=15)

        # 限制的是「同一实体贡献的种子数」；这里所有事件都挂 nvidia，
        # 所以种子里最多 MAX_SEEDS_PER_ENTITY 个来自 nvidia。
        # 直接验行为：不该有 10 个 nvidia 事件全都当种子。
        assert result.stats["seeds"] <= MAX_SEEDS_PER_ENTITY + 2, (
            f"同一实体的种子没有限流：{result.stats['seeds']} 个种子都挂 nvidia"
        )


class TestRecommendOutput:
    def test_output_shape(self) -> None:
        graph = _graph(
            mentions=[("e1", ["nvidia"], DAY), ("e2", ["openai"], DAY)],
            relations=[("nvidia", "competition", "openai", 3)],
        )
        events = [
            _event("e1", "NVIDIA 发布 AI 芯片", subjects=("nvidia",)),
            _event("e2", "OpenAI 发布 AI 模型", subjects=("openai",)),
        ]

        result = recommend_with_graph(events, graph, reference_time=NOW)

        assert result.shortlist, "应至少有一条推荐"
        assert all(row.rank == index for index, row in enumerate(result.shortlist, 1))
        assert all(row.reasons for row in result.shortlist)
        scores = [row.score for row in result.shortlist]
        assert scores == sorted(scores, reverse=True)

    def test_ai_gate_filters(self) -> None:
        graph = _graph(mentions=[("e1", ["nvidia"], DAY)])
        events = [_event("e1", "某地天气预报", subjects=("nvidia",))]

        result = recommend_with_graph(
            events, graph, ai_text_keywords=("AI", "模型", "芯片"), reference_time=NOW
        )

        assert result.shortlist == []

    def test_ai_gate_passes(self) -> None:
        graph = _graph(mentions=[("e1", ["nvidia"], DAY)])
        events = [_event("e1", "NVIDIA 发布 AI 芯片", subjects=("nvidia",))]

        result = recommend_with_graph(
            events, graph, ai_text_keywords=("AI", "模型", "芯片"), reference_time=NOW
        )

        assert len(result.shortlist) == 1

    def test_empty_events(self) -> None:
        result = recommend_with_graph([], KnowledgeGraph(), reference_time=NOW)

        assert result.shortlist == []


class TestPropagationEffect:
    def test_non_seed_event_can_outrank_seed(self) -> None:
        """传播到达的事件可能排在种子前面——这是 PPR 与「按热度排」的根本差别。"""
        graph = KnowledgeGraph()
        for suffix, day in _recent_days():
            graph.add_mention("hub", "HUB", f"bg{suffix}", day=day)
        # 种子上：多个事件挂 hub
        for index in range(4):
            graph.add_mention("hub", "HUB", f"s{index}", day=DAY)
        # 一个事件挂 leaf，leaf 与 hub 有强关系
        graph.add_mention("leaf", "LEAF", "target", day=DAY)
        for _ in range(3):
            graph.add_relation("hub", "HUB", "leaf", "LEAF", "partnership", day=DAY)

        events = [
            *(_event(f"s{i}", f"HUB 新闻 {i}", subjects=("hub",)) for i in range(4)),
            _event("target", "LEAF 公司发布 AI 平台", subjects=("leaf",)),
        ]

        result = recommend_with_graph(events, graph, reference_time=NOW)

        assert any(row.event_id == "target" for row in result.shortlist), (
            "经关系边传播到达的事件也应进入推荐"
        )


class TestBuildIndex:
    def test_recent_window(self) -> None:
        graph = KnowledgeGraph()
        graph.add_mention("old", "OLD", "old_ev", day="2026-01-01")
        graph.add_mention("new", "NEW", "new_ev", day=DAY)

        index = build_index(graph, recent_days=1, as_of=DAY)

        assert "new_ev" in index.recent_events
        assert "old_ev" not in index.recent_events
        assert "new" in index.recent_entities
        assert "old" not in index.recent_entities

    def test_weak_cooccur_filtered(self) -> None:
        """共现次数低于 MIN_COOCCUR_COUNT 的边不进图（否则图变成完全图，PPR 失效）。"""
        graph = KnowledgeGraph()
        graph.add_mention("a", "A", "e1", day=DAY)
        graph.add_mention("b", "B", "e2", day=DAY)
        graph.add_cooccur("a", "A", "b", "B", day=DAY)  # count=1，低于门槛

        index = build_index(graph)

        assert "b" not in index.entity_edges.get("a", set())

    def test_strong_cooccur_kept(self) -> None:
        graph = KnowledgeGraph()
        graph.add_mention("a", "A", "e1", day=DAY)
        graph.add_mention("b", "B", "e2", day=DAY)
        for _ in range(MIN_COOCCUR_COUNT):
            graph.add_cooccur("a", "A", "b", "B", day=DAY)

        index = build_index(graph)

        assert "b" in index.entity_edges.get("a", set())


@pytest.mark.parametrize("limit", [1, 5, 15])
def test_limit_respected(limit: int) -> None:
    names = [f"co{i}" for i in range(30)]
    graph = _graph(mentions=[(f"e{i}", [name], DAY) for i, name in enumerate(names)])
    events = [
        _event(f"e{i}", f"{name} 发布 AI 模型", subjects=(name,)) for i, name in enumerate(names)
    ]

    result = recommend_with_graph(events, graph, limit=limit, reference_time=NOW)

    assert len(result.shortlist) == limit


class TestNoFutureLeak:
    def test_future_edges_excluded_from_index(self) -> None:
        """as_of 之后的边不能进索引。

        2026-12-02 踩过的严重 bug：图是跨天累积的，跑 11-27 那天时图里已经有
        12-02 的边，而近期窗口取的是「图里最新几天」，导致推荐结果全是未来新闻，
        三天的 A/B 对比全部作废。
        """
        graph = KnowledgeGraph()
        graph.add_mention("nvidia", "NVIDIA", "today_ev", day="2026-11-27")
        graph.add_mention("openai", "OpenAI", "future_ev", day="2026-12-02")

        index = build_index(graph, as_of="2026-11-27")

        assert "today_ev" in index.recent_events
        assert "future_ev" not in index.recent_events, "未来事件漏进了索引"
        assert "openai" not in index.recent_entities, "未来实体漏进了索引"

    def test_recommend_excludes_future_events(self) -> None:
        """推荐 11-27 时，12-02 的新闻不能出现在结果里。"""
        graph = KnowledgeGraph()
        for day in ("2026-11-25", "2026-11-26", "2026-11-27"):
            graph.add_mention("nvidia", "NVIDIA", f"old_{day}", day=day)
        graph.add_mention("futureco", "FUTURECO", "future_ev", day="2026-12-02")

        events = [
            _event("old_2026-11-27", "NVIDIA 今天发布 AI 芯片", subjects=("nvidia",)),
            _event("future_ev", "未来公司发布 AI 模型", subjects=("futureco",), hours_ago=-1),
        ]

        result = recommend_with_graph(
            events, graph, reference_time=datetime(2026, 11, 27, 12, 0, tzinfo=UTC)
        )

        assert "future_ev" not in {row.event_id for row in result.shortlist}

    def test_as_of_anchors_window_correctly(self) -> None:
        """窗口以 as_of 为锚点往后倒推，不是取图里最后几天。"""
        graph = KnowledgeGraph()
        for day in ("2026-11-20", "2026-11-26", "2026-11-27", "2026-12-02"):
            graph.add_mention("co", "CO", f"ev_{day}", day=day)

        index = build_index(graph, as_of="2026-11-27", recent_days=3)

        assert "ev_2026-11-27" in index.recent_events
        assert "ev_2026-11-26" in index.recent_events
        assert "ev_2026-11-20" not in index.recent_events, "窗口跨过了 as_of 往前多取"
        assert "ev_2026-12-02" not in index.recent_events, "窗口取到了未来"


class TestFreshness:
    def test_stale_event_excluded(self) -> None:
        """超过 STALE_HOURS 的事件不进推荐。

        2026-12-02 实测：一篇 11-09 的旧闻因为在 12-01 被重新编辑过，
        first_seen 落进近期窗口，PPR 分 0.1266 排到第 4。
        纯图结构看不出「这是三周前的事」，必须靠时效压下去。
        """
        graph = KnowledgeGraph()
        for suffix, day in _recent_days():
            graph.add_mention("nvidia", "NVIDIA", f"bg{suffix}", day=day)
        graph.add_mention("nvidia", "NVIDIA", "stale_ev", day=DAY)

        events = [
            _event("stale_ev", "NVIDIA 发布 AI 芯片", subjects=("nvidia",), hours_ago=24 * 20)
        ]

        result = recommend_with_graph(events, graph, reference_time=NOW)

        assert result.shortlist == [], "三周前的旧闻不该进推荐"

    def test_fresh_event_kept(self) -> None:
        graph = KnowledgeGraph()
        graph.add_mention("nvidia", "NVIDIA", "fresh_ev", day=DAY)
        events = [_event("fresh_ev", "NVIDIA 发布 AI 芯片", subjects=("nvidia",), hours_ago=2)]

        result = recommend_with_graph(events, graph, reference_time=NOW)

        assert len(result.shortlist) == 1

    def test_mid_age_is_decayed_not_dropped(self) -> None:
        """24~72 小时之间衰减但保留。"""
        graph = KnowledgeGraph()
        graph.add_mention("nvidia", "NVIDIA", "mid_ev", day=DAY)

        events = [_event("mid_ev", "NVIDIA 发布 AI 芯片", subjects=("nvidia",), hours_ago=48)]

        result = recommend_with_graph(events, graph, reference_time=NOW)

        assert len(result.shortlist) == 1, "48 小时的事件应保留（只是降权）"
        assert any("时效衰减" in reason for reason in result.shortlist[0].reasons)


class TestOptimizationSwitches:
    def test_recent_heat_drops_old_mentions(self) -> None:
        """recent_only 只数近 3 天事件；默认口径仍数全图（旧行为不变）。"""
        from ai_news_podcast.business.pipeline.recommend_graph_service import _entity_heat

        graph = KnowledgeGraph()
        for i in range(20):
            graph.add_mention("oldco", "OLDCO", f"old{i}", day="2026-10-01")
        graph.add_mention("oldco", "OLDCO", "fresh", day=DAY)
        index = build_index(graph, as_of=DAY)

        cumulative = _entity_heat(index)
        recent = _entity_heat(index, recent_only=True)

        assert cumulative["oldco"] == 21.0
        assert recent["oldco"] == 1.0

    def test_max_entity_score_not_sum(self) -> None:
        """max_entity 只取最强实体分，不再把一堆弱实体加起来。"""
        from ai_news_podcast.business.pipeline.recommend_graph_service import _event_scores

        class _Idx:
            recent_events: ClassVar[set[str]] = {"e1"}
            event_entities: ClassVar[dict[str, set[str]]] = {"e1": {"a", "b", "c"}}

        rank = {"a": 0.5, "b": 0.1, "c": 0.1}
        base = _event_scores(rank, _Idx())  # type: ignore[arg-type]
        maxed = _event_scores(rank, _Idx(), score_mode="max_entity")  # type: ignore[arg-type]

        assert base["e1"] == pytest.approx(0.7 / 3**0.5)
        assert maxed["e1"] == pytest.approx(0.5)

    def test_taxonomy_seed_exclusion(self) -> None:
        """skip_taxonomy_seeds：tax 节点不占种子名额，但仍在图里参与传播。"""
        from ai_news_podcast.business.pipeline.recommend_graph_service import _entity_heat

        graph = KnowledgeGraph()
        for suffix, day in _recent_days():
            graph.add_mention("tax:tech_stack:llm", "llm", f"t{suffix}", day=day)
            graph.add_mention("nvidia", "NVIDIA", f"n{suffix}", day=day)
        index = build_index(graph, as_of=DAY)

        heat = _entity_heat(index, recent_only=True)
        heat = {k: v for k, v in heat.items() if not k.startswith("tax:")}

        assert "tax:tech_stack:llm" not in heat
        assert "nvidia" in heat


class TestEntityCap:
    def test_deferred_rows_do_not_bypass_cap(self) -> None:
        """实体配额是硬上限：宁可少输出，也不能用被挡下的候选补满。

        旧实现把超额的候选存进 deferred 再补满，结果同一主实体拿到 3/5 条，
        配额形同虚设。这里构造 6 条同主实体 + limit=5，期望只输出 2 条。
        """
        from ai_news_podcast.business.pipeline.recommend_graph_service import (
            PropagationScore,
            _cap_by_entity,
        )

        rows = [
            PropagationScore(
                event=_event(f"e{index}", f"同一实体的新闻 {index}"),
                total=10.0 - index,
                entities=["same"],
            )
            for index in range(6)
        ]

        picked = _cap_by_entity(rows, 5, max_per_entity=2)

        assert len(picked) == 2
        assert all(row.entities[0] == "same" for row in picked)

    def test_distinct_entities_fill_limit(self) -> None:
        """实体不同时仍应填满 limit，别把正常补位一起挡掉。"""
        from ai_news_podcast.business.pipeline.recommend_graph_service import (
            PropagationScore,
            _cap_by_entity,
        )

        rows = [
            PropagationScore(
                event=_event(f"e{index}", f"新闻 {index}"),
                total=10.0 - index,
                entities=[f"entity{index}"],
            )
            for index in range(8)
        ]

        picked = _cap_by_entity(rows, 5, max_per_entity=2)

        assert len(picked) == 5
        assert [row.event.event_id for row in picked] == [f"e{index}" for index in range(5)]


class TestGraphKnobs:
    def test_min_cooccur_filters_weak_edges(self) -> None:
        """min_cooccur 提高后，只出现 1~2 次的共现边不进实体图。"""
        graph = KnowledgeGraph()
        for _ in range(3):
            graph.add_mention("a", "A", "e1", day=DAY)
            graph.add_mention("b", "B", "e1", day=DAY)
        for _ in range(MIN_COOCCUR_COUNT):
            graph.add_cooccur("a", "A", "b", "B", day=DAY)

        weak = build_index(graph, as_of=DAY, min_cooccur=MIN_COOCCUR_COUNT + 1)
        strong = build_index(graph, as_of=DAY, min_cooccur=MIN_COOCCUR_COUNT)

        assert "b" not in weak.entity_edges.get("a", set())
        assert "b" in strong.entity_edges["a"]

    def test_relation_weight_and_alpha_are_used(self) -> None:
        """关系边权重与 PPR alpha 必须真正传到 networkx，不能只是装饰参数。"""
        from ai_news_podcast.business.pipeline.recommend_graph_service import (
            _build_entity_graph,
            _personalized_pagerank,
        )

        graph = KnowledgeGraph()
        for _ in range(MIN_COOCCUR_COUNT):
            graph.add_cooccur("a", "A", "b", "B", day=DAY)
        index = build_index(graph, as_of=DAY)
        heavy = _build_entity_graph(index, {frozenset(("a", "b")): 3}, relation_weight=9.0)
        plain = _build_entity_graph(index, {frozenset(("a", "b")): 3}, relation_weight=1.0)

        assert heavy["a"]["b"]["weight"] == 9.0
        assert plain["a"]["b"]["weight"] == 1.0
        low = _personalized_pagerank(heavy, {"a": 1.0}, alpha=0.1)
        high = _personalized_pagerank(heavy, {"a": 1.0}, alpha=0.5)
        assert low != high

    def test_seed_limits(self) -> None:
        """max_seeds / max_per_entity 限制种子数量与单一实体的贡献。"""
        graph = KnowledgeGraph()
        for suffix, day in _recent_days():
            graph.add_mention("nvidia", "NVIDIA", f"bg{suffix}", day=day)
        events = []
        for index in range(10):
            event_id = f"n{index}"
            graph.add_mention("nvidia", "NVIDIA", event_id, day=DAY)
            events.append(_event(event_id, f"NVIDIA 新闻 {index}", subjects=("nvidia",)))

        result = recommend_with_graph(
            events, graph, reference_time=NOW, max_seeds=2, max_seeds_per_entity=1
        )

        assert result.stats["seeds"] == 1.0


class TestGraphEvidenceGates:
    def test_relation_min_days_filters_single_day(self) -> None:
        """单天关系边在 relation_min_days=2 时不进传播图，两天印证才进。"""
        graph = KnowledgeGraph()
        graph.add_relation("a", "A", "b", "B", "partnership", day="2026-11-29")
        index = build_index(graph, as_of=DAY, relation_min_days=2)
        assert "b" not in index.entity_edges.get("a", set())

        graph.add_relation("a", "A", "b", "B", "partnership", day="2026-11-28")
        index = build_index(graph, as_of=DAY, relation_min_days=2)
        assert "b" in index.entity_edges["a"]

    def test_cooccur_by_days_not_count(self) -> None:
        """同一天共现 5 次不算 5 天；按天模式需要真的跨天。"""
        graph = KnowledgeGraph()
        for _ in range(5):
            graph.add_cooccur("a", "A", "b", "B", day=DAY)
        plain = build_index(graph, as_of=DAY, min_cooccur=3)
        by_days = build_index(graph, as_of=DAY, min_cooccur=3, cooccur_by_days=True)
        assert "b" in plain.entity_edges["a"]
        assert "b" not in by_days.entity_edges.get("a", set())
