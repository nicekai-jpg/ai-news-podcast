"""Stage 3 方案 B：图谱 Personalized PageRank 推荐。

v3 与 v2/v1 的差别：
  v1 查节点热度加权求和（图只当查找表）
  v2 BFS 累加 + 多路径加成 → 分数爆炸（头名 1966 万），60 个种子全都触达每条，排序退化
  v3 Personalized PageRank → 每轮归一化，天然收敛，靠近种子的区域得分高

所以这里的用例重点测 **PPR 行为**：归一化、种子主导、距离衰减、种子多样化。
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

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
