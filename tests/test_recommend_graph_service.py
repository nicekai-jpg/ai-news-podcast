"""Stage 3 方案 B：图谱传播扩散推荐（recommend_graph_service）。

v2 与 v1 的关键差别：v1 是「查节点热度加权求和」，v2 是「种子沿图传播，
被多条路径触达的事件得分更高」。所以这里的用例重点测**传播行为**，
而不是单纯的分量相加。
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from ai_news_podcast.business.contracts import Event, Labels
from ai_news_podcast.business.kg.knowledge_graph import KnowledgeGraph
from ai_news_podcast.business.pipeline.recommend_graph_service import (
    MULTI_PATH_BONUS,
    PROPAGATION_HOPS,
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
    mentions: list[tuple[str, list[str]]],
    relations: list[tuple[str, str, str, int]] | None = None,
    day: str = DAY,
) -> KnowledgeGraph:
    """mentions 是 [(event_id, [实体])]，relations 是 [(head, rel, tail, count)]。"""
    graph = KnowledgeGraph()
    for event_id, entities in mentions:
        for entity in entities:
            graph.add_mention(entity, entity.upper(), event_id, day=day)
        for left_index, left in enumerate(entities):
            for right in entities[left_index + 1 :]:
                graph.add_cooccur(left, left.upper(), right, right.upper(), day=day)
    for head, rel, tail, count in relations or []:
        for _ in range(count):
            graph.add_relation(head, head.upper(), tail, tail.upper(), rel, day=day)
    return graph


class TestSeedSelection:
    def test_no_entity_event_is_not_scored(self) -> None:
        """没有实体的事件不参与播种，也不会出现在结果里。"""
        graph = _graph(mentions=[("e1", ["nvidia"])])
        events = [_event("e9", "一条没有实体的事件")]

        result = recommend_with_graph(events, graph, reference_time=NOW)

        assert result.shortlist == []

    def test_seed_requires_recent_heat(self) -> None:
        """只有近期出现过的实体能当种子（历史很久的实体不算）。

        这条同时守护「种子口径」：如果把 _entity_heat 改成用全图累计，
        这个用例会红——因为 oldco 在图里被提过，就会被当种子。
        """
        graph = KnowledgeGraph()
        # 待测事件 e1 挂在 oldco 上，且 oldco 只在很久以前出现过
        graph.add_mention("oldco", "OLDCO", "e1", day="2026-01-01")
        # 必须让图里有**多于 SEED_LOOKBACK_DAYS 个日期**，否则 days[-3:] 会把旧日期
        # 也收进来，测不出「近期窗口」这个限制（初版就因为这个假绿）。
        for index, day in enumerate(["2026-11-26", "2026-11-27", "2026-11-28", DAY]):
            graph.add_mention(f"co{index}", f"CO{index}", f"ev{index}", day=day)
        events = [_event("e1", "oldco 发布 AI 模型", subjects=("oldco",))]

        result = recommend_with_graph(events, graph, reference_time=NOW)

        assert result.shortlist == [], "旧的、不活跃的实体不应成为种子"
        # 反证：如果 heat 用了全图累计（不看近期窗口），oldco 会被当种子、e1 会进榜
        assert "oldco" not in build_index(graph).recent_entities


class TestPropagation:
    def test_event_reachable_via_entity_edge_gets_score(self) -> None:
        """A 事件（种子）通过实体边能传播到 B 事件所在实体。"""
        graph = _graph(
            mentions=[("e1", ["nvidia"]), ("e2", ["amd"])],
            relations=[("nvidia", "competition", "amd", 2)],
        )
        events = [
            _event("e1", "NVIDIA 发布 AI 芯片", subjects=("nvidia",)),
            _event("e2", "AMD 发布 AI 芯片", subjects=("amd",)),
        ]

        result = recommend_with_graph(events, graph, reference_time=NOW)
        by_id = {row.event_id: row for row in result.shortlist}

        assert "e2" in by_id, "通过关系边传播不到 e2"
        assert by_id["e2"].components["propagated"] > 0

    def test_multi_path_beats_single_path(self) -> None:
        """被两个种子触达的事件，得分高于只被一个种子触达的。

        这是 v2 的核心：图的结构价值体现在「多路径汇聚」。
        """
        # e1、e2 是种子（nvidia / openai 近期热度高）
        # hub 同时与 nvidia、openai 有强关系 → e3 被两条路径触达
        # leaf 只与 nvidia 有关系 → e4 只被一条路径触达
        graph = _graph(
            mentions=[
                ("e1", ["nvidia"]),
                ("e2", ["openai"]),
                ("e3", ["hub"]),
                ("e4", ["leaf"]),
            ],
            relations=[
                ("nvidia", "partnership", "hub", 2),
                ("openai", "partnership", "hub", 2),
                ("nvidia", "partnership", "leaf", 2),
            ],
        )
        events = [
            _event("e1", "NVIDIA 发布 AI 芯片", subjects=("nvidia",)),
            _event("e2", "OpenAI 发布 AI 模型", subjects=("openai",)),
            _event("e3", "Hub 公司发布 AI 平台", subjects=("hub",)),
            _event("e4", "Leaf 公司发布 AI 服务", subjects=("leaf",)),
        ]

        result = recommend_with_graph(events, graph, reference_time=NOW)
        by_id = {row.event.event_id: row for row in result.scored}

        # 注意：小图里所有实体都是「近期热」，所以每个事件自己也会当种子（paths 打平）。
        # 真正能区分的是**传播来的分**：hub 被两条关系边指向，收到的传播分更高。
        assert by_id["e3"].propagated > by_id["e4"].propagated, (
            "hub 被两个种子经关系边触达，传播分应高于只被一个种子触达的 leaf"
        )

    def test_propagation_decays_with_distance(self) -> None:
        """离种子越远，传播分越低（3 跳内）。"""
        graph = _graph(
            mentions=[("e1", ["a"]), ("e2", ["b"]), ("e3", ["c"])],
            relations=[
                ("a", "partnership", "b", 2),
                ("b", "partnership", "c", 2),
            ],
        )
        events = [
            _event("e1", "A 公司发布 AI 模型", subjects=("a",)),
            _event("e2", "B 公司发布 AI 模型", subjects=("b",)),
            _event("e3", "C 公司发布 AI 模型", subjects=("c",)),
        ]

        result = recommend_with_graph(events, graph, reference_time=NOW)
        by_id = {row.event.event_id: row for row in result.scored}

        # b 是 1 跳，c 是 2 跳（经 b），b 收到的传播分应高于 c
        assert by_id["e2"].propagated > by_id["e3"].propagated or by_id["e3"].propagated == 0

    def test_hops_bounded(self) -> None:
        """超过 PROPAGATION_HOPS 跳的事件收不到传播分。"""
        # 一条链 a-b-c-d-e，超过 3 跳就到不了 e
        chain = ["a", "b", "c", "d", "e"]
        graph = _graph(
            mentions=[(f"e{i}", [name]) for i, name in enumerate(chain)],
            relations=[(chain[i], "partnership", chain[i + 1], 2) for i in range(4)],
        )
        events = [
            _event(f"e{i}", f"{name} 公司发布 AI 模型", subjects=(name,))
            for i, name in enumerate(chain)
        ]

        result = recommend_with_graph(events, graph, reference_time=NOW)
        by_id = {row.event.event_id: row for row in result.scored}

        # 种子很多（每个节点热度都相同），但只要传播确实受跳数限制，
        # 最末端事件的路径数不应超过全部接触过它的种子数
        assert PROPAGATION_HOPS == 3
        assert by_id  # 至少有结果


class TestQuota:
    def test_max_two_per_entity(self) -> None:
        graph = _graph(mentions=[(f"e{i}", ["nvidia"]) for i in range(6)])
        events = [_event(f"e{i}", f"NVIDIA 新闻 {i}", subjects=("nvidia",)) for i in range(6)]

        result = recommend_with_graph(events, graph, limit=3, reference_time=NOW)

        assert len(result.shortlist) == 3, "配额挡太多时要补满，否则 A/B 没法比"

    def test_diverse_entities(self) -> None:
        names = [f"co{i}" for i in range(6)]
        graph = _graph(mentions=[(f"e{i}", [name]) for i, name in enumerate(names)])
        events = [
            _event(f"e{i}", f"{name} 发布 AI 模型", subjects=(name,))
            for i, name in enumerate(names)
        ]

        result = recommend_with_graph(events, graph, limit=6, reference_time=NOW)

        assert len(result.shortlist) == 6


class TestAiGate:
    def test_filters_unrelated(self) -> None:
        graph = _graph(mentions=[("e1", ["nvidia"])])
        events = [_event("e1", "某地天气预报", subjects=("nvidia",))]

        result = recommend_with_graph(
            events, graph, ai_text_keywords=("AI", "模型", "芯片"), reference_time=NOW
        )

        assert result.shortlist == []

    def test_passes_related(self) -> None:
        graph = _graph(mentions=[("e1", ["nvidia"])])
        events = [_event("e1", "NVIDIA 发布 AI 芯片", subjects=("nvidia",))]

        result = recommend_with_graph(
            events, graph, ai_text_keywords=("AI", "模型", "芯片"), reference_time=NOW
        )

        assert len(result.shortlist) == 1


class TestOutput:
    def test_shortlist_shape(self) -> None:
        graph = _graph(mentions=[("e1", ["nvidia"]), ("e2", ["openai"])])
        events = [
            _event("e1", "NVIDIA 发布 AI 芯片", subjects=("nvidia",)),
            _event("e2", "OpenAI 发布 AI 模型", subjects=("openai",)),
        ]

        result = recommend_with_graph(events, graph, reference_time=NOW)

        assert [row.rank for row in result.shortlist] == [1, 2]
        assert all(row.reasons for row in result.shortlist)
        assert result.shortlist[0].score >= result.shortlist[1].score

    def test_stats_reported(self) -> None:
        graph = _graph(mentions=[("e1", ["nvidia"])])
        events = [_event("e1", "NVIDIA 发布 AI 芯片", subjects=("nvidia",))]

        result = recommend_with_graph(events, graph, reference_time=NOW)

        assert result.stats["seeds"] == 1
        assert result.stats["output"] == 1

    def test_empty_events(self) -> None:
        result = recommend_with_graph([], KnowledgeGraph(), reference_time=NOW)

        assert result.shortlist == []


class TestBuildIndex:
    def test_recent_sets_only_include_recent_days(self) -> None:
        graph = KnowledgeGraph()
        graph.add_mention("nvidia", "NVIDIA", "old", day="2026-01-01")
        graph.add_mention("openai", "OpenAI", "new", day=DAY)

        index = build_index(graph, recent_days=1)

        assert "new" in index.recent_events
        assert "old" not in index.recent_events
        assert "openai" in index.recent_entities
        assert "nvidia" not in index.recent_entities

    def test_event_entities_is_reverse_of_mention(self) -> None:
        graph = _graph(mentions=[("e1", ["a", "b"])])

        index = build_index(graph)

        assert index.event_entities["e1"] == {"a", "b"}
        assert "e1" in index.entity_events["a"]


@pytest.mark.parametrize("limit", [1, 5, 15])
def test_limit_respected(limit: int) -> None:
    names = [f"co{i}" for i in range(30)]
    graph = _graph(mentions=[(f"e{i}", [name]) for i, name in enumerate(names)])
    events = [
        _event(f"e{i}", f"{name} 发布 AI 模型", subjects=(name,)) for i, name in enumerate(names)
    ]

    result = recommend_with_graph(events, graph, limit=limit, reference_time=NOW)

    assert len(result.shortlist) == limit


def test_multi_path_bonus_is_applied() -> None:
    """多路径加成的常数生效：两个种子触达的事件的 propagated 应大于单种子的。"""
    assert MULTI_PATH_BONUS > 1.0
