"""Stage 2.6 框架层编排：只跑给定事件、落盘、失败不炸。"""

from __future__ import annotations

import json
from pathlib import Path

from ai_news_podcast.business.contracts import Event
from ai_news_podcast.business.kg.frame_stage import run_frames_stage

_TEXT = "OpenAI 今天发布了 GPT-5.2，定价为每百万 token 1 美元。"
_CLAIM = (
    '[{"type":"release","subject":"OpenAI","subject_type":"company","object":"GPT-5.2",'
    '"object_type":"product","quote":"OpenAI 今天发布了 GPT-5.2","source":"S1"}]'
)


def _event(event_id: str = "e1") -> Event:
    return Event(
        event_id=event_id,
        representative_title="OpenAI 发布 GPT-5.2",
        summary="",
        item_ids=["i1"],
    )


def _items() -> list[dict]:
    return [{"item_id": "i1", "title": "OpenAI 发布 GPT-5.2", "full_text": _TEXT}]


def test_writes_claims_and_manifest(tmp_path: Path) -> None:
    stats = run_frames_stage(
        events=[_event()],
        items=_items(),
        event_ids=["e1"],
        generate=lambda _p: _CLAIM,
        date_str="2026-11-25",
        data_root=tmp_path,
        limit=5,
        samples=2,
    )
    assert stats["events"] == 1
    assert stats["claims"] == 1
    lines = (tmp_path / "facts" / "frames-2026-11-25.jsonl").read_text().splitlines()
    assert len(lines) == 1
    assert json.loads(lines[0])["claim_type"] == "release"
    manifest = json.loads((tmp_path / "facts" / "frames-manifest-2026-11-25.json").read_text())
    assert manifest["events_with_claims"] == 1


def test_llm_failure_yields_empty_but_ok(tmp_path: Path) -> None:
    stats = run_frames_stage(
        events=[_event()],
        items=_items(),
        event_ids=["e1"],
        generate=lambda _p: None,
        date_str="2026-11-25",
        data_root=tmp_path,
        limit=5,
        samples=1,
    )
    assert stats["claims"] == 0
    assert stats["ok"] is True
    assert (tmp_path / "facts" / "frames-2026-11-25.jsonl").exists()


def test_unknown_event_ids_are_ignored(tmp_path: Path) -> None:
    stats = run_frames_stage(
        events=[_event()],
        items=_items(),
        event_ids=["missing", "e1"],
        generate=lambda _p: "[]",
        date_str="2026-11-25",
        data_root=tmp_path,
        limit=5,
        samples=1,
    )
    assert stats["events"] == 1
