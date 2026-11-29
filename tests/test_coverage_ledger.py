"""Tests for coverage ledger (cross-day dedup memory)."""

from __future__ import annotations

from pathlib import Path

from ai_news_podcast.business.coverage.ledger import (
    CoverageEntry,
    append_entry,
    is_covered,
    load_ledger,
    save_ledger,
)


class TestLedger:
    def test_missing_file_returns_empty(self, tmp_path: Path) -> None:
        ledger = load_ledger(tmp_path / "nope.json")
        assert ledger == {"version": 1, "entries": []}

    def test_append_and_roundtrip(self, tmp_path: Path) -> None:
        ledger = load_ledger(tmp_path / "ledger.json")
        entry = CoverageEntry(
            event_id="e1",
            title="DeepSeek 发布 V4.1",
            links=["https://a.com/x?utm_source=t"],
            first_covered="2026-11-01",
            last_covered="2026-11-01",
        )
        append_entry(ledger, entry)
        path = save_ledger(tmp_path / "ledger.json", ledger)
        reloaded = load_ledger(path)
        assert len(reloaded["entries"]) == 1
        assert reloaded["entries"][0]["event_id"] == "e1"

    def test_append_idempotent_and_updates_sequence(self) -> None:
        ledger = {"version": 1, "entries": []}
        append_entry(ledger, CoverageEntry(event_id="e1", last_covered="2026-11-01", sequence=1))
        append_entry(ledger, CoverageEntry(event_id="e1", last_covered="2026-11-03", sequence=2))
        assert len(ledger["entries"]) == 1
        assert ledger["entries"][0]["last_covered"] == "2026-11-03"
        assert ledger["entries"][0]["sequence"] == 2

    def test_is_covered_by_event_id_or_link(self) -> None:
        ledger = {
            "version": 1,
            "entries": [
                {"event_id": "e1", "links": ["https://a.com/x"]},
            ],
        }
        assert is_covered(ledger, event_id="e1")
        assert is_covered(ledger, links=["https://a.com/x?utm_source=1"])
        assert not is_covered(ledger, links=["https://b.com/y"])


class TestAppendEntryIdempotency:
    """账本幂等：同一事件次日多一条报道时不能堆成两条。

    event_id 是「成员条目 id 排序后哈希」，次日多一条同事件报道就会换 id，
    所以判重不能只比 event_id（2026-11-28 修）。
    """

    def test_same_links_merged(self) -> None:
        from ai_news_podcast.business.coverage.ledger import CoverageEntry, append_entry

        ledger = {"version": 1, "entries": []}
        # 标题必须**明显不同**，否则判重会走「标题相似」那条路，
        # 测不到链接判重（第一次写这个用例就踩了这个坑：bug 注入了测试仍通过）
        first = CoverageEntry(
            event_id="a" * 64,
            title="OpenAI 发布 GPT-6 模型",
            links=["https://x.com/a?utm_source=tw"],
            last_covered="2026-11-26",
        )
        second = CoverageEntry(
            event_id="b" * 64,  # 不同 id，同一链接
            title="昨日人工智能行业要闻汇总",
            links=["https://x.com/a"],
            last_covered="2026-11-27",
        )

        append_entry(ledger, first)
        append_entry(ledger, second)

        assert len(ledger["entries"]) == 1
        assert ledger["entries"][0]["last_covered"] == "2026-11-27"

    def test_different_events_not_merged(self) -> None:
        from ai_news_podcast.business.coverage.ledger import CoverageEntry, append_entry

        ledger = {"version": 1, "entries": []}
        append_entry(
            ledger, CoverageEntry(event_id="a" * 64, title="OpenAI 发布", links=["https://x.com/a"])
        )
        append_entry(
            ledger,
            CoverageEntry(event_id="b" * 64, title="Anthropic 融资", links=["https://y.com/b"]),
        )

        assert len(ledger["entries"]) == 2

    def test_replay_is_idempotent(self) -> None:
        """原样重放不应新增条目（同日重跑的场景）。"""
        from ai_news_podcast.business.coverage.ledger import (
            CoverageEntry,
            append_entry,
            load_ledger,
        )

        real = load_ledger(Path(__file__).resolve().parents[1] / "data/coverage/ledger.json")
        ledger = {"version": 1, "entries": [dict(e) for e in real["entries"]]}
        before = len(ledger["entries"])

        for raw in real["entries"]:
            append_entry(ledger, CoverageEntry.from_dict(raw))

        assert len(ledger["entries"]) == before
