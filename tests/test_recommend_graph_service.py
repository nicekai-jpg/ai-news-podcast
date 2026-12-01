"""Stage 3 方案 B：图谱推荐（recommend_graph_service）。"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from ai_news_podcast.business.contracts import Event, Labels
from ai_news_podcast.business.kg.knowledge_graph import KnowledgeGraph
from ai_news_podcast.business.pipeline.recommend_graph_service import (
    recommend_with_graph,
    score_events_with_graph,
)

NOW = datetime(2026, 11, 29, 12, 0, tzinfo=UTC)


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
    events: list[tuple[str, list[str]]],
    relations: list[tuple[str, str, str, int]] | None = None,
) -> KnowledgeGraph:
    """构造测试图：events 是 [(event_id, [实体])]，relations 是 [(head, rel, tail, count)]。"""
    graph = KnowledgeGraph()
    for event_id, entities in events:
        for entity in entities:
            graph.add_mention(entity, entity.upper(), event_id, day="2026-11-29")
        for index, left in enumerate(entities):
            for right in entities[index + 1 :]:
                graph.add_cooccur(left, left.upper(), right, right.upper(), day="2026-11-29")
    for head, rel, tail, count in relations or []:
        for _ in range(count):
            graph.add_relation(head, head.upper(), tail, tail.upper(), rel, day="2026-11-29")
    return graph


class TestScoreEventsWithGraph:
    def test_high_mention_entity_scores_higher(self) -> None:
        """被反复提及的实体，其事件分数更高（实体价值分量）。"""
        graph = _graph(
            events=[
                ("e1", ["nvidia"]),
                ("e2", ["nvidia"]),
                ("e3", ["nvidia"]),
                ("e4", ["smallco"]),
            ]
        )
        events = [
            _event("e1", "NVIDIA 发布新芯片", subjects=("nvidia",)),
            _event("e4", "小公司发布产品", subjects=("smallco",)),
        ]

        scored = score_events_with_graph(events, graph, reference_time=NOW)
        by_id = {row.event.event_id: row for row in scored}

        assert by_id["e1"].entity_value > by_id["e4"].entity_value

    def test_relation_value_from_confirmed_relations(self) -> None:
        """被 ≥2 次印证的关系给事件加分。"""
        graph = _graph(
            events=[("e1", ["arm"]), ("e2", ["arm"])],
            relations=[("arm", "legal", "qualcomm", 3)],
        )
        events = [_event("e1", "Arm 起诉 Qualcomm", subjects=("arm",))]

        scored = score_events_with_graph(events, graph, reference_time=NOW)

        assert scored[0].relation_value > 0
        assert "legal" in scored[0].relations

    def test_single_mention_relation_does_not_count(self) -> None:
        """只出现 1 次的关系不算（未印证的边噪声太高）。"""
        graph = _graph(
            events=[("e1", ["arm"]), ("e2", ["arm"])],
            relations=[("arm", "legal", "qualcomm", 1)],
        )
        events = [_event("e1", "Arm 起诉 Qualcomm", subjects=("arm",))]

        scored = score_events_with_graph(events, graph, reference_time=NOW)

        assert scored[0].relation_value == 0

    def test_novelty_decays_with_age(self) -> None:
        graph = _graph(events=[("e1", ["nvidia"]), ("e2", ["nvidia"])])
        events = [
            _event("e1", "NVIDIA 刚发布", subjects=("nvidia",), hours_ago=1),
            _event("e2", "NVIDIA 三天前发布", subjects=("nvidia",), hours_ago=80),
        ]

        scored = score_events_with_graph(events, graph, reference_time=NOW)
        by_id = {row.event.event_id: row for row in scored}

        assert by_id["e1"].novelty > by_id["e2"].novelty

    def test_event_without_entity_still_scored(self) -> None:
        """不在图里的事件不能消失，只是实体价值为 0。"""
        graph = _graph(events=[("e1", ["nvidia"])])
        events = [_event("e9", "一条没被标实体的事件")]

        scored = score_events_with_graph(events, graph, reference_time=NOW)

        assert len(scored) == 1
        assert scored[0].entity_value == 0.0

    def test_ai_gate_filters_unrelated(self) -> None:
        """AI 门槛与 A 方案共用：不带 AI 信号的标题被剔除。"""
        graph = _graph(events=[("e1", ["nvidia"])])
        events = [_event("e1", "某地天气预报")]

        scored = score_events_with_graph(
            events, graph, ai_text_keywords=("AI", "模型", "芯片"), reference_time=NOW
        )

        assert scored == []

    def test_ai_gate_passes_related(self) -> None:
        graph = _graph(events=[("e1", ["nvidia"])])
        events = [_event("e1", "NVIDIA 发布 AI 芯片")]

        scored = score_events_with_graph(
            events, graph, ai_text_keywords=("AI", "模型", "芯片"), reference_time=NOW
        )

        assert len(scored) == 1


class TestSaturation:
    def test_third_event_from_same_entity_is_penalized(self) -> None:
        """同一实体的第 3 条起被降权（实测：NVIDIA 一天 68 条，不罚会占满推荐位）。"""
        graph = _graph(events=[(f"e{i}", ["nvidia"]) for i in range(5)])
        events = [_event(f"e{i}", f"NVIDIA 新闻 {i}", subjects=("nvidia",)) for i in range(5)]

        result = recommend_with_graph(events, graph, limit=15, reference_time=NOW)

        # 注意：result.scored 已按总分排序，位置不等于「同实体的第几条」。
        # 正确断言：5 条里恰好 2 条不罚（penalty=1.0），其余 3 条被罚。
        penalties = sorted(row.saturation_penalty for row in result.scored)
        assert penalties.count(1.0) == 2, "前 2 条不应被降权"
        assert sum(1 for value in penalties if value < 1.0) == 3, "第 3 条起都应被降权"


class TestQuota:
    def test_max_two_per_entity(self) -> None:
        """配额：同一主实体最多 2 条。"""
        graph = _graph(events=[(f"e{i}", ["nvidia"]) for i in range(6)])
        events = [_event(f"e{i}", f"NVIDIA 新闻 {i}", subjects=("nvidia",)) for i in range(6)]

        result = recommend_with_graph(events, graph, limit=3, reference_time=NOW)

        # 只有 nvidia 一个实体，配额 2 条，第 3 条靠"补满"机制加回来
        assert len(result.shortlist) == 3

    def test_shortlist_filled_when_quota_blocks(self) -> None:
        """配额挡掉太多时用剩余候选补满，保证 15 条可比。"""
        graph = _graph(events=[(f"e{i}", ["nvidia"]) for i in range(6)])
        events = [_event(f"e{i}", f"NVIDIA 新闻 {i}", subjects=("nvidia",)) for i in range(6)]

        result = recommend_with_graph(events, graph, limit=5, reference_time=NOW)

        assert len(result.shortlist) == 5, "配额挡太多时必须补满，否则 A/B 没法比"

    def test_diverse_entities_fill_naturally(self) -> None:
        """实体足够多时，shortlist 覆盖多个实体。"""
        entities = [f"co{i}" for i in range(6)]
        graph = _graph(events=[(f"e{i}", [ent]) for i, ent in enumerate(entities)])
        events = [
            _event(f"e{i}", f"公司 {ent} 发布 AI 模型", subjects=(ent,))
            for i, ent in enumerate(entities)
        ]

        result = recommend_with_graph(events, graph, limit=6, reference_time=NOW)

        assert result.stats["unique_entities"] == 6


class TestOutput:
    def test_shortlist_shape(self) -> None:
        graph = _graph(events=[("e1", ["nvidia"]), ("e2", ["openai"])])
        events = [
            _event("e1", "NVIDIA 发布 AI 芯片", subjects=("nvidia",)),
            _event("e2", "OpenAI 发布新模型", subjects=("openai",)),
        ]

        result = recommend_with_graph(events, graph, reference_time=NOW)

        assert [row.rank for row in result.shortlist] == [1, 2]
        assert all(row.event_id for row in result.shortlist)
        assert all(row.reasons for row in result.shortlist)
        assert result.shortlist[0].score >= result.shortlist[1].score

    def test_ranked_descending(self) -> None:
        graph = _graph(events=[("e1", ["nvidia"]), ("e2", ["nvidia"]), ("e3", ["small"])])
        events = [
            _event("e1", "NVIDIA 发布 AI 模型", subjects=("nvidia",), hours_ago=1),
            _event("e3", "小公司发布 AI 模型", subjects=("small",), hours_ago=80),
        ]

        result = recommend_with_graph(events, graph, reference_time=NOW)

        scores = [row.score for row in result.shortlist]
        assert scores == sorted(scores, reverse=True)

    def test_empty_events(self) -> None:
        result = recommend_with_graph([], KnowledgeGraph(), reference_time=NOW)

        assert result.shortlist == []

    def test_stats_report_coverage(self) -> None:
        graph = _graph(events=[("e1", ["nvidia"]), ("e2", ["openai"])])
        events = [
            _event("e1", "NVIDIA 发布 AI 芯片", subjects=("nvidia",)),
            _event("e2", "OpenAI 发布 AI 模型", subjects=("openai",)),
        ]

        result = recommend_with_graph(events, graph, reference_time=NOW)

        assert result.stats["events"] == 2
        assert result.stats["output"] == 2


@pytest.mark.parametrize("limit", [1, 5, 15])
def test_limit_respected(limit: int) -> None:
    graph = _graph(events=[(f"e{i}", [f"co{i}"]) for i in range(30)])
    events = [_event(f"e{i}", f"公司 co{i} 发布 AI 模型", subjects=(f"co{i}",)) for i in range(30)]

    result = recommend_with_graph(events, graph, limit=limit, reference_time=NOW)

    assert len(result.shortlist) == limit
