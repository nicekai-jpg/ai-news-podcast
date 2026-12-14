"""跨期线索：关系边渲染成背景句，以及 prompt 注入开关。"""

from __future__ import annotations

from ai_news_podcast.business.contracts import Event, Labels, ShortlistEntry
from ai_news_podcast.business.editorial.config import config_from_mapping
from ai_news_podcast.business.editorial.prompts import build_commentary_prompt
from ai_news_podcast.business.kg.knowledge_graph import KnowledgeGraph
from ai_news_podcast.business.kg.timeline_context import build_timeline_lines


def _event() -> Event:
    return Event(
        event_id="evt-1",
        representative_title="Arm 起诉 Qualcomm",
        summary="Arm 就授权纠纷起诉 Qualcomm。",
        item_ids=["item-1"],
        independent_sources=2,
        labels=Labels(subjects=[{"id": "arm", "name": "Arm", "primary": True}]),
    )


def _graph() -> KnowledgeGraph:
    graph = KnowledgeGraph()
    graph.add_relation(
        "arm",
        "Arm",
        "qualcomm",
        "Qualcomm",
        "legal",
        day="2026-11-25",
        item_id="i1",
        evidence="Arm 起诉 Qualcomm",
        published_at="2026-11-20T10:00:00+00:00",
    )
    return graph


def test_renders_first_seen_and_status() -> None:
    lines = build_timeline_lines(_event(), _graph(), today="2026-11-25")
    assert len(lines) == 1
    assert "首见于 2026-11-20" in lines[0]
    assert "早 5 天" in lines[0]
    assert "当前仍活跃" in lines[0]
    assert "诉讼" in lines[0]


def test_no_edges_returns_empty() -> None:
    lines = build_timeline_lines(_event(), KnowledgeGraph(), today="2026-11-25")
    assert lines == []


def test_prompt_contains_timeline_block_only_when_passed() -> None:
    entry = ShortlistEntry(rank=1, event_id="evt-1", score=1.0)
    config = config_from_mapping({})
    event = _event()
    with_block = build_commentary_prompt(
        entry, event, config=config, timeline=["Arm ↔ Qualcomm：诉讼，首见于 2026-11-20"]
    )
    without = build_commentary_prompt(entry, event, config=config)
    assert "## 跨期线索" in with_block
    assert "## 跨期线索" not in without
