"""Tests for the v3 pipeline orchestrator (stages mocked, no network)."""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path
from typing import Any, ClassVar

from ai_news_podcast.business.contracts import (
    Commentary,
    EditorialReview,
    Event,
    Fact,
    Item,
    PodcastReview,
    ShortlistEntry,
)
from ai_news_podcast.business.pipeline.v3_runner_service import (
    load_item_evidence,
    make_llm_judge,
    run_v3_pipeline,
)


def _fake_modules(monkeypatch: Any, tmp_path: Path) -> dict[str, Any]:
    calls: dict[str, Any] = {}

    def fake_collect(config_path: Any, date_str: str, output_path: Any, **kwargs: Any) -> Path:
        calls["collect"] = {"config_path": str(config_path), "date_str": date_str, **kwargs}
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"fake-raw")
        return path

    monkeypatch.setattr("ai_news_podcast.business.collect.runner.collect_and_write", fake_collect)

    event = Event(
        event_id="e1",
        representative_title="DeepSeek 发布新模型",
        item_ids=["i1"],
        source_count=3,
        independent_sources=2,
        sequence=1,
        continuity_id="c1",
        evidence_score=4.0,
    )

    def fake_build_ocean(
        raw_path: Any,
        *,
        date_str: str,
        history_dir: Any,
        ledger_path: Any,
        config_path: Any,
        mode: str = "components",
    ) -> Any:
        calls["ocean"] = {
            "raw_path": str(raw_path),
            "history_dir": str(history_dir),
            "mode": mode,
        }
        ocean_dir = Path(history_dir) / date_str
        ocean_dir.mkdir(parents=True, exist_ok=True)
        (ocean_dir / "events.json").write_text(json.dumps([event.to_dict()]), encoding="utf-8")
        items = [
            Item(
                item_id="i1",
                channel="c1_rss",
                source="s",
                source_label="S",
                title="t",
                link="https://example.com/1",
                full_text="DeepSeek 发布新模型，参数 100B。",
            )
        ]
        (ocean_dir / "items.json").write_text(
            json.dumps([item.to_dict() for item in items]), encoding="utf-8"
        )
        return types.SimpleNamespace(events=[event], items=items, continuity=[])

    ocean_mod = types.ModuleType("ai_news_podcast.business.ocean.build")
    ocean_mod.build_ocean = fake_build_ocean  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "ai_news_podcast.business.ocean.build", ocean_mod)

    shortlist = [
        ShortlistEntry(
            rank=1, event_id="e1", score=4.5, reasons=["impact"], evidence_item_ids=["i1"]
        )
    ]

    def fake_recommend(events: Any, **kwargs: Any) -> list[ShortlistEntry]:
        calls["recommend"] = {"events": len(list(events))}
        return shortlist

    monkeypatch.setattr("ai_news_podcast.business.recommend.service.recommend", fake_recommend)

    def fake_commentaries(
        shortlist_arg: Any, events_arg: Any, llm_call: Any, **kwargs: Any
    ) -> list[Commentary]:
        calls["commentaries"] = {
            "llm": callable(llm_call),
            "item_evidence": bool(kwargs.get("item_evidence")),
        }
        return [
            Commentary(event_id="e1", headline="h", facts=[Fact(text="f", evidence_ids=["i1"])])
        ]

    monkeypatch.setattr(
        "ai_news_podcast.business.editorial.commentary.build_commentaries", fake_commentaries
    )

    def fake_report_review(*args: Any, **kwargs: Any) -> EditorialReview:
        calls["report_review"] = {"rows": len(list(args[0])) if args else 0}
        return EditorialReview(overall="ok", items=[])

    def fake_podcast_review(*args: Any, **kwargs: Any) -> PodcastReview:
        calls["podcast_review"] = {"script": bool(args[0]) if args else False}
        return PodcastReview(overall="ok", show_notes="notes")

    monkeypatch.setattr(
        "ai_news_podcast.business.editorial.review.build_report_review", fake_report_review
    )
    monkeypatch.setattr(
        "ai_news_podcast.business.editorial.review.build_podcast_review", fake_podcast_review
    )

    def fake_script(*args: Any, **kwargs: Any) -> str:
        calls["script"] = {"item_evidence": bool(args[2]) if len(args) > 2 else False}
        return "[CHAPTER] 开场\n[Host A] 你好\n[Host B] 你好"

    monkeypatch.setattr("ai_news_podcast.business.editorial.script.build_script", fake_script)
    return calls


def test_run_v3_pipeline_flow(tmp_path: Path, monkeypatch: Any) -> None:
    monkeypatch.chdir(tmp_path)
    calls = _fake_modules(monkeypatch, tmp_path)
    data_dir = tmp_path / "data"
    result = run_v3_pipeline(
        "2026-11-09", data_dir=data_dir, llm_cfg={"model": "fake"}, radar_enabled=False
    )

    assert result.raw_path.exists()
    assert result.events_path.exists()
    assert result.shortlist_path.exists()
    assert result.commentary_path.exists()
    assert result.report_path is not None and result.report_path.exists()
    assert result.script_path is not None and result.script_path.exists()
    assert calls["recommend"]["events"] == 1
    assert calls["commentaries"]["item_evidence"] is True
    assert calls["script"]["item_evidence"] is True
    assert calls["report_review"]["rows"] == 1
    assert calls["podcast_review"]["script"] is True
    assert result.report_review_path is not None and result.report_review_path.exists()
    assert result.podcast_review_path is not None and result.podcast_review_path.exists()

    ledger = json.loads((data_dir / "coverage" / "ledger.json").read_text(encoding="utf-8"))
    assert ledger["entries"][0]["event_id"] == "e1"
    assert ledger["entries"][0]["links"] == ["https://example.com/1"]


def test_load_item_evidence(tmp_path: Path) -> None:
    ocean_dir = tmp_path / "ocean" / "2026-11-09"
    ocean_dir.mkdir(parents=True)
    (ocean_dir / "items.json").write_text(
        json.dumps([{"item_id": "i1", "full_text": "body", "summary": "s"}]), encoding="utf-8"
    )
    assert load_item_evidence(ocean_dir) == {"i1": "body"}

    (ocean_dir / "items.json").unlink()
    assert load_item_evidence(ocean_dir) == {}


def test_make_llm_judge_parses_json() -> None:
    judge = make_llm_judge(lambda prompt: '```json\n{"e1": {"impact": 5, "reason": "重要"}}\n```')
    result = judge([Event(event_id="e1", representative_title="t")])
    assert result["e1"]["impact"] == 5


def test_make_llm_judge_bad_output_returns_empty() -> None:
    judge = make_llm_judge(lambda prompt: "not json at all")
    assert judge([Event(event_id="e1", representative_title="t")]) == {}


class TestRadarStage:
    def test_disabled_returns_none(self, tmp_path: Path) -> None:
        from ai_news_podcast.business.pipeline.v3_runner_service import _run_radar_stage

        assert (
            _run_radar_stage(
                events=[],
                data_dir=tmp_path,
                config_root=tmp_path,
                date_str="2026-11-09",
                enabled=False,
            )
            is None
        )

    def test_returns_radar_from_builder(self, tmp_path: Path, monkeypatch: Any) -> None:
        import ai_news_podcast.business.pipeline.gh_radar_service as gh
        from ai_news_podcast.business.pipeline.v3_runner_service import _run_radar_stage

        async def fake_build(settings: Any, date_str: str, data_dir: Any, titles: Any, **kw: Any):
            return {"date": date_str, "projects": [{"repo": "a/b", "stars": 10}], "meta": {}}

        monkeypatch.setattr(gh, "build_radar", fake_build)
        radar = _run_radar_stage(
            events=[],
            data_dir=tmp_path,
            config_root=tmp_path,
            date_str="2026-11-09",
            enabled=True,
        )
        assert radar and radar["projects"][0]["repo"] == "a/b"

    def test_failure_is_swallowed(self, tmp_path: Path, monkeypatch: Any) -> None:
        import ai_news_podcast.business.pipeline.gh_radar_service as gh
        from ai_news_podcast.business.pipeline.v3_runner_service import _run_radar_stage

        async def boom(*args: Any, **kwargs: Any):
            raise RuntimeError("github down")

        monkeypatch.setattr(gh, "build_radar", boom)
        assert (
            _run_radar_stage(
                events=[],
                data_dir=tmp_path,
                config_root=tmp_path,
                date_str="2026-11-09",
                enabled=True,
            )
            is None
        )


class TestStage1Options:
    """Stage 1 采集参数必须读 config/pipeline_v3.yaml，而不是写死在签名里。

    2026-11-28 修之前：window_hours/max_workers/fetch_fulltext 只认 argparse 默认值，
    yaml 改了完全不生效（只有 GHA 传 --max-workers 才掩盖了问题）。
    """

    SETTINGS: ClassVar[dict] = {
        "window_hours": 48,
        "max_workers": 16,
        "fetch_fulltext": False,
        "request_interval": 0.25,
        "retries": 5,
        "http_timeout": 30,
        "rsshub_workers": 2,
        "rsshub_timeout": 60,
    }

    def test_reads_config_when_no_override(self) -> None:
        from ai_news_podcast.business.pipeline.v3_runner_service import _stage1_options

        opts = _stage1_options(self.SETTINGS)

        assert opts["window_hours"] == 48
        assert opts["max_workers"] == 16
        assert opts["fetch_fulltext"] is False
        assert opts["retries"] == 5
        assert opts["timeout"] == 30.0

    def test_explicit_args_override_config(self) -> None:
        from ai_news_podcast.business.pipeline.v3_runner_service import _stage1_options

        opts = _stage1_options(self.SETTINGS, max_workers=24, fetch_fulltext=True)

        assert opts["max_workers"] == 24
        assert opts["fetch_fulltext"] is True
        assert opts["window_hours"] == 48  # 未覆盖的仍读配置

    def test_falls_back_when_config_missing(self) -> None:
        from ai_news_podcast.business.pipeline.v3_runner_service import _stage1_options

        opts = _stage1_options({})

        assert opts["window_hours"] == 72
        assert opts["max_workers"] == 8
        assert opts["fetch_fulltext"] is True


class TestResolvePaths:
    """pipeline.selection_dir / coverage_ledger 此前写在 yaml 里却没人读。"""

    def test_uses_configured_paths(self) -> None:
        from pathlib import Path

        from ai_news_podcast.business.pipeline.v3_runner_service import _resolve_paths

        selection, ledger = _resolve_paths(
            Path("data"),
            {"selection_dir": "data/sel", "coverage_ledger": "data/cov/led.json"},
        )

        assert selection.name == "sel"
        assert ledger.name == "led.json"

    def test_defaults_when_unconfigured(self) -> None:
        from pathlib import Path

        from ai_news_podcast.business.pipeline.v3_runner_service import _resolve_paths

        selection, ledger = _resolve_paths(Path("data"), {})

        assert selection == Path("data/selection")
        assert ledger == Path("data/coverage/ledger.json")


class TestBroadcastEventIds:
    """账本记「播报过」的事件，不是「日报点评过」的。

    2026-11-27 实际故障：日报只有 7 条、播客讲 15 条，但账本只记了 7 条，
    第 8~15 名次日不会被跨日去重挡住，会重新来抢名额。
    """

    @staticmethod
    def _events(n: int) -> list:
        from ai_news_podcast.business.contracts import Event

        return [Event(event_id=f"e{i}", representative_title=f"t{i}") for i in range(n)]

    @staticmethod
    def _rows(n: int) -> list:
        from ai_news_podcast.business.contracts import Commentary

        return [Commentary(event_id=f"e{i}", headline=f"h{i}") for i in range(n)]

    def test_prefers_script_events_over_report_rows(self) -> None:
        from ai_news_podcast.business.pipeline.v3_runner_service import _broadcast_event_ids

        ids = _broadcast_event_ids(self._events(15), self._rows(7))

        assert len(ids) == 15, "账本只记了日报行（2026-11-27 的回归）"

    def test_falls_back_to_report_rows_without_script(self) -> None:
        """--skip-script 时没有文稿，退回日报行。"""
        from ai_news_podcast.business.pipeline.v3_runner_service import _broadcast_event_ids

        ids = _broadcast_event_ids([], self._rows(8))

        assert len(ids) == 8


class TestBriefMetadataRawCount:
    """metadata.total_raw 必须是真实采集条目数，不是「事件来源数之和」。

    2026-11-29 修之前：11-28 报 525，真实 items 598，于是去重率算成 2%
    （真实 16.2%），差 8 倍。
    """

    def test_total_raw_counts_items_not_source_sum(self, tmp_path) -> None:
        from ai_news_podcast.business.contracts import Event, ShortlistEntry
        from ai_news_podcast.business.pipeline.v3_runner_service import build_brief_compat

        # 3 个事件，共 4 个成员条目；每个事件 source_count 都被标成 5（模拟虚高）
        events = [
            Event(
                event_id="e1",
                representative_title="t1",
                item_ids=["i1", "i2"],
                source_count=5,
                summary="s",
            ),
            Event(event_id="e2", representative_title="t2", item_ids=["i3"], source_count=5),
            Event(event_id="e3", representative_title="t3", item_ids=["i4"], source_count=5),
        ]
        ocean = tmp_path / "ocean"
        ocean.mkdir()
        (ocean / "items.json").write_text(
            json.dumps(
                [
                    {"item_id": f"i{n}", "title": f"i{n}", "link": f"https://x/{n}"}
                    for n in range(1, 5)
                ]
            ),
            encoding="utf-8",
        )
        shortlist = [ShortlistEntry(rank=1, event_id="e1", score=5.0)]

        brief = build_brief_compat(
            date_str="2026-11-29",
            events=events,
            shortlist=shortlist,
            ocean_dir=ocean,
        )

        assert brief["metadata"]["total_raw"] == 4, "应为真实条目数 4，而不是 source_count 之和 15"
        # total_deduped 是「进入事件的条目数」，与事件数 3 区分开
        assert brief["metadata"]["total_deduped"] == 4
        assert brief["metadata"]["total_clusters"] == 3


class TestStage1WindowAnchor:
    """Stage 1 的采集窗口必须锚定到**指定日期**，不是 datetime.now()。

    2026-12-02 踩过：补跑历史日期时 collect_all 的 now 默认取当前时间，
    导致「2026-11-27」那份 events.json 里 574 个事件有 456 个是 11-29~12-02 的新闻，
    按日期补跑完全没有回溯效果，三天的 A/B 对比全部作废。
    """

    def test_collect_gets_reference_time_of_target_date(
        self, tmp_path: Path, monkeypatch: Any
    ) -> None:
        monkeypatch.chdir(tmp_path)
        calls = _fake_modules(monkeypatch, tmp_path)

        run_v3_pipeline(
            "2026-11-09", data_dir=tmp_path / "data", llm_cfg={"model": "fake"}, radar_enabled=False
        )

        now = calls["collect"].get("now")
        assert now is not None, "collect_and_write 没拿到 now，窗口会退回 datetime.now()"
        assert now.strftime("%Y-%m-%d") == "2026-11-09", f"窗口锚点错了：{now}"
        assert now.hour == 12, f"应为该日 UTC 12:00（北京 20:00），实际 {now}"
