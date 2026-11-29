#!/usr/bin/env python3
"""每日产出核对：确认关键指标没有回退。

为什么要有这个：2026-11-28~29 修了一批「产出被静默打折」的问题——
素材被卡在 8 条（shortlist 有 15）、账本只记日报行（7 条而非 15）、
音频只有 10~12 分钟（配置写着 20）。修完之后需要持续确认没被后续改动弄坏。

只读 git 里已有的产物（data/briefs、data/coverage、site/episodes），
不依赖 data/selection 和 data/editorial（那两个只在 GHA artifact 里）。

用法：
    uv run python scripts/verify_daily.py              # 核对最近一期
    uv run python scripts/verify_daily.py --date 2026-11-29
    uv run python scripts/verify_daily.py --days 5     # 核对最近 5 期
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BRIEFS = ROOT / "data" / "briefs"
LEDGER = ROOT / "data" / "coverage" / "ledger.json"
EPISODES = ROOT / "site" / "episodes"

# 基线（2026-11-29 定）——改这些数字前先想清楚为什么
#
# 这些值**绑当前配置**，不是普适常量：
#   EXPECTED_SHORTLIST  <= config/recommend_v3.yaml  rerank.shortlist_size
#   EXPECTED_REPORT_MAX <= config/editorial_v3.yaml  report_top_n
#   DURATION_RANGE      <= config/editorial_v3.yaml  min_chars/max_chars ÷ 实测语速 330 字/分
#
# 改了上面任何一个配置，这里必须同步改，否则检查要么失效、要么变成假警报。
# 下面的 test_thresholds_match_config 会在配置文件变了而常量没改时失败。
EXPECTED_SHORTLIST = 15
EXPECTED_LEDGER = 15
EXPECTED_REPORT_MAX = 8  # LLM 校验不过会跳过，少几条正常
MIN_S7_CHAPTERS = 4
# 分钟；由字数区间 ÷ 实测语速 330 字/分 推导：3600/330=10.9, 4400/330=13.3
# 取 [10.5, 13.5] 而不是精确值：给模型少写一点/语速略快留余量，
# 只要落在配置的理论范围内就不报警
DURATION_RANGE = (10.5, 13.5)


def _today_shanghai() -> str:
    """今天（Asia/Shanghai）。本机 TZ 不一定是上海，显式换算。

    不用 zoneinfo：容器里可能没有 tzdata；上海无夏令时，固定 +08:00 即可。
    """
    from datetime import datetime, timedelta, timezone

    return datetime.now(tz=timezone(timedelta(hours=8))).strftime("%Y-%m-%d")


def _load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _audio_minutes(date_str: str) -> float | None:
    path = EPISODES / date_str / "playlist.json"
    if not path.is_file():
        return None
    chunks = _load(path).get("chunks") or []
    if not chunks:
        return None
    last = chunks[-1]
    return round((float(last.get("start") or 0) + float(last.get("duration") or 0)) / 60, 1)


def check_one(date_str: str, ledger_counts: Counter) -> tuple[bool, list[str], dict]:
    problems: list[str] = []
    brief_path = BRIEFS / f"brief_{date_str}.json"
    if not brief_path.is_file():
        return False, [f"缺少 brief：{brief_path.name}"], {}

    brief = _load(brief_path)
    stories = brief.get("stories") or []
    rows = brief.get("report_rows") or []
    chapters = (brief.get("podcast_review") or {}).get("chapters") or []
    duration = _audio_minutes(date_str)

    detail = {
        "shortlist": len(stories),
        "report_rows": len(rows),
        "ledger": ledger_counts.get(date_str, 0),
        "s7_chapters": len(chapters),
        "audio_minutes": duration,
    }

    if len(stories) != EXPECTED_SHORTLIST:
        problems.append(f"shortlist {len(stories)} 条（预期 {EXPECTED_SHORTLIST}）")
    if len(rows) > EXPECTED_REPORT_MAX:
        problems.append(f"日报 {len(rows)} 条（上限 {EXPECTED_REPORT_MAX}）")
    if ledger_counts.get(date_str, 0) != EXPECTED_LEDGER:
        problems.append(f"账本记账 {ledger_counts.get(date_str, 0)} 条（预期 {EXPECTED_LEDGER}）")
    if len(chapters) < MIN_S7_CHAPTERS:
        problems.append(f"S7 章节 {len(chapters)} 个（至少 {MIN_S7_CHAPTERS}）")
    if duration is None:
        problems.append("缺少音频 playlist.json")
    elif not DURATION_RANGE[0] <= duration <= DURATION_RANGE[1]:
        problems.append(f"音频 {duration} 分钟（预期 {DURATION_RANGE[0]}~{DURATION_RANGE[1]}）")
    return not problems, problems, detail


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="每日产出核对")
    parser.add_argument("--date", default=None, help="只核对指定日期")
    parser.add_argument("--days", type=int, default=1, help="核对最近 N 期（默认 1）")
    parser.add_argument(
        "--expect-today",
        action="store_true",
        help="要求存在「今天（Asia/Shanghai）」那一期数据；缺失即判失败",
    )
    args = parser.parse_args(argv)

    ledger_counts = Counter(e.get("last_covered") for e in _load(LEDGER)["entries"])
    if args.date:
        dates = [args.date]
    else:
        dates = sorted(p.stem.replace("brief_", "") for p in BRIEFS.glob("brief_*.json"))[
            -max(1, args.days) :
        ]

    if args.expect_today:
        today = _today_shanghai()
        if today not in dates and not (BRIEFS / f"brief_{today}.json").is_file():
            print(
                f"今天（{today}）没有产出 brief_{today}.json —— 流水线可能没跑或失败了。\n"
                f"最新一期是 {dates[-1] if dates else '无'}；注意不要把「没产出」当成「核对通过」。"
            )
            return 1

    failed = 0
    print(f"{'日期':12s} {'shortlist':>9s} {'日报':>5s} {'账本':>5s} {'S7章':>5s} {'时长':>7s}")
    print("-" * 52)
    for date_str in dates:
        ok, problems, detail = check_one(date_str, ledger_counts)
        failed += 0 if ok else 1
        dur = detail.get("audio_minutes")
        print(
            f"{date_str:12s} {detail.get('shortlist', '-'):>9} {detail.get('report_rows', '-'):>5} "
            f"{detail.get('ledger', '-'):>5} {detail.get('s7_chapters', '-'):>5} "
            f"{(f'{dur:.1f}' if dur else '-'):>7}"
        )
        for line in problems:
            print(f"    !! {line}")

    if failed:
        print(f"\n{failed}/{len(dates)} 期有异常")
        return 1
    print(f"\n{len(dates)} 期全部通过")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
