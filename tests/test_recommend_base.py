"""recommend.base 的共享基础函数。

重点守住 `reference_time_for_day`：这是 2026-11-28 新增、当天就改错过一次的函数。

犯过的错：一开始取「该日北京时间 12:00」，指标从 0.61 掉到 0.59，还被错误地
解释成「口径变更的必然代价」。实际是 12:00 太早——11-24 有 4% 的事件晚于 12:00，
age 被 `max(0.0)` 截成 0，当成「最新」处理。改成 20:00 才对。
"""

from __future__ import annotations

from datetime import UTC, date, datetime

import pytest

from ai_news_podcast.business.recommend.base import (
    REFERENCE_HOUR_LOCAL,
    reference_time_for_day,
)


class TestReferenceTimeForDay:
    def test_matches_historical_eval_convention(self) -> None:
        """必须等于「该日 12:00 UTC」——历史评测脚本一直用这个口径。"""
        expected = datetime.strptime("2026-11-27", "%Y-%m-%d").replace(hour=12, tzinfo=UTC)

        assert reference_time_for_day("2026-11-27") == expected

    def test_reference_hour_is_20_shanghai(self) -> None:
        """20:00 而不是 12:00：12:00 会把当日晚于它的新闻压成 age=0。

        这条断言是防回归的核心——改回 12:00 会立刻失败。
        """
        assert REFERENCE_HOUR_LOCAL == 20
        local = reference_time_for_day("2026-11-24")
        assert local is not None
        # UTC 04:00 = 北京 12:00（错误值）；UTC 12:00 = 北京 20:00（正确值）
        assert local.hour == 12
        assert local.tzinfo is not None

    def test_accepts_date_object(self) -> None:
        assert reference_time_for_day(date(2026, 11, 27)) == reference_time_for_day("2026-11-27")

    @pytest.mark.parametrize("bad", ["", "not-a-date", None])
    def test_unparseable_returns_none(self, bad: str | None) -> None:
        assert reference_time_for_day(bad) is None

    def test_is_tz_aware(self) -> None:
        """返回必须带时区，否则与事件时间相减会 TypeError。"""
        result = reference_time_for_day("2026-11-27")
        assert result is not None and result.tzinfo is not None
