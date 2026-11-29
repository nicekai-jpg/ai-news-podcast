#!/usr/bin/env python3
"""扩展推荐金标：把 shortlist 里还没判过的条目补齐。

为什么要这个：`eval_17day.py` 的 P@8/P@15 只统计「shortlist 里恰好有金标」的槽位。
17 天里还有 112 个 shortlist 槽位没判过，已判只剩 141 个——样本太少，
项目自己的标准是 ≥20 天才下结论。补齐后约 253 个槽位。

做法：对每个日期跑一次推荐，找出 shortlist 中没有 worth_publishing 的条目，
用 LLM 判「值不值得上节目」，输出成和其他 gold_*.jsonl 一样的格式。

用法：
    # 1. 先看要补多少条（不花钱）
    uv run python scripts/expand_gold_shortlist.py --dry-run

    # 2. 实际调用 LLM（需要 MINIMAX_API_KEY）
    uv run python scripts/expand_gold_shortlist.py \
        --out data/eval/recommend/gold_shortlist_extra_llm.jsonl

产出默认 reviewed=false，人工抽检后再改 —— 和其他 gold 文件一致。
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

OCEAN = ROOT / "data" / "ocean"
# 与 eval_17day.py 的 RECO_GOLD 保持一致：扩标只看这 4 个文件里已有的判定
EXISTING_GOLD = [
    ROOT / "data/eval/recommend/gold_v1_llm.jsonl",
    ROOT / "data/eval/recommend/gold_8day_pool4_llm.jsonl",
    ROOT / "data/eval/recommend/gold_coarse_grid_llm.jsonl",
    ROOT / "data/eval/recommend/gold_17day_llm.jsonl",
]

PROMPT = """你是科技播客「今日AI看点」的主编。判断下面这条 AI 新闻**值不值得在今天的节目里播**。

硬性标准：**必须是具体的行业事件**——有明确的发布、上线、发布政策、融资收购、
人事变动、监管处罚、事故、或带可核实数字的经营数据。

以下一律判 false（这是最容易判错的地方）：
- 学术论文 / arXiv 预印本 / benchmark 榜单，即使标题提到大模型或效果很好
- 行业趋势综述、观点评论、深度特写，但没有一个具体的新事件
- 开发者演示、技术博客、实践教程
- 与 AI 无关的硬件数码新闻

判 true 的例子：「某公司发布 X 模型」「某机构开源 Y」「X 收购 Y」「某部门出台 Z 规定」
判 false 的例子：「XX 论文提出新方法」「AI 加速落地千行百业」「某团队深度解析某芯片」
「某学者证明某猜想」（除非是公司/机构正式发布的成果）

只输出一个 JSON 对象，不要 markdown 代码块，不要解释：
{{"worth_publishing": true 或 false, "why": "20 字以内理由"}}

标题：{title}
摘要：{summary}
来源：{source}
"""


def load_existing() -> dict[str, dict[str, dict]]:
    gold: dict[str, dict[str, dict]] = {}
    from ai_news_podcast.business.eval.recommend_eval import normalize_title

    for path in EXISTING_GOLD:
        if not path.is_file():
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            gold.setdefault(str(row.get("date")), {})[normalize_title(row.get("title"))] = row
    return gold


def collect_targets(days: list[str]) -> list[dict[str, Any]]:
    """返回 shortlist 中尚未判定的条目。"""
    from ai_news_podcast.business.contracts import Event
    from ai_news_podcast.business.eval.recommend_eval import normalize_title
    from ai_news_podcast.business.recommend.base import reference_time_for_day
    from ai_news_podcast.business.recommend.service import recommend

    gold = load_existing()
    targets: list[dict[str, Any]] = []
    for day in days:
        events_path = OCEAN / day / "events.json"
        if not events_path.is_file():
            continue
        events = [Event.from_dict(r) for r in json.loads(events_path.read_text(encoding="utf-8"))]
        by_id = {str(e.event_id): e for e in events}
        shortlist = recommend(
            events,
            config_path=ROOT / "config" / "recommend_v3.yaml",
            reference_time=reference_time_for_day(day),
        )
        for entry in shortlist:
            event = by_id[str(entry.event_id)]
            key = normalize_title(event.representative_title)
            row = gold.get(day, {}).get(key)
            if row is not None and row.get("worth_publishing") is not None:
                continue
            targets.append(
                {
                    "date": day,
                    "event_id": str(event.event_id),
                    "title": event.representative_title,
                    "summary": event.summary or "",
                    "source": _best_source(event),
                }
            )
    return targets


def _best_source(event: Any) -> str:
    tier = getattr(event, "best_source_tier", 3)
    count = getattr(event, "independent_sources", 1)
    return f"来源数 {count}，可信档 tier{tier}"


def judge_one(row: dict[str, Any], llm_cfg: dict[str, Any]) -> dict[str, Any] | None:
    from ai_news_podcast.business.pipeline.llm_client_service import call_llm

    prompt = PROMPT.format(title=row["title"], summary=row["summary"][:400], source=row["source"])
    raw = call_llm(prompt, llm_cfg)
    if not raw:
        return None
    start, end = raw.find("{"), raw.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        payload = json.loads(raw[start : end + 1])
    except json.JSONDecodeError:
        return None
    worth = payload.get("worth_publishing")
    if not isinstance(worth, bool):
        return None
    return {
        "date": row["date"],
        "title": row["title"],
        "summary": row["summary"][:300],
        "worth_publishing": worth,
        "why": str(payload.get("why") or "")[:80],
        "prelabel_worth": None,
        "prelabel_relevance": None,
        "label_source": "llm_prelabel",
        "reviewed": False,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="扩展推荐金标：补齐 shortlist 未判条目")
    parser.add_argument(
        "--out", default=str(ROOT / "data/eval/recommend/gold_shortlist_extra_llm.jsonl")
    )
    parser.add_argument("--days", default=None, help="只处理这些日期（逗号分隔）")
    parser.add_argument("--dry-run", action="store_true", help="只统计，不调用 LLM")
    parser.add_argument("--api-key-env", default="MINIMAX_API_KEY")
    args = parser.parse_args(argv)

    days = (
        [d.strip() for d in args.days.split(",") if d.strip()]
        if args.days
        else sorted(p.name for p in OCEAN.iterdir() if p.is_dir() and (p / "events.json").is_file())
    )
    targets = collect_targets(days)
    print(f"待补标注：{len(targets)} 条（{len({t['date'] for t in targets})} 天）")
    for t in targets[:5]:
        print(f"  {t['date']} {t['title'][:40]}")
    if len(targets) > 5:
        print(f"  ... 还有 {len(targets) - 5} 条")
    if args.dry_run or not targets:
        return 0

    if not os.environ.get(args.api_key_env):
        print(f"缺少环境变量 {args.api_key_env}，无法调用 LLM（可先用 --dry-run 看数量）")
        return 1

    import dataclasses

    from ai_news_podcast.data.config.loader_dao import load_config

    app_cfg = load_config(ROOT / "config" / "config.yaml")
    llm_cfg = (
        dataclasses.asdict(app_cfg.llm)
        if dataclasses.is_dataclass(app_cfg.llm)
        else dict(app_cfg.llm)
    )
    llm_cfg.update({"model": "MiniMax-M3.1-Flash", "max_output_tokens": 4096, "timeout": 180})
    # 本调用只输出一个短 JSON（含 "worth_publishing" 判定），默认 >=10 字符的
    # 空响应校验会把它判成失败，见 openai_adapter_service.SHORT_OUTPUT_MIN_CHARS。
    llm_cfg["min_output_chars"] = 10

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    with out_path.open("w", encoding="utf-8") as fh:
        for index, row in enumerate(targets, start=1):
            result = judge_one(row, llm_cfg)
            if result is None:
                print(f"  [{index}/{len(targets)}] 跳过（LLM 无有效输出）：{row['title'][:30]}")
                continue
            fh.write(json.dumps(result, ensure_ascii=False) + "\n")
            written += 1
            if index % 10 == 0:
                print(f"  进度 {index}/{len(targets)}")
    print(f"已写入 {written} 条 -> {out_path}")
    positives = 0
    for line in out_path.read_text(encoding="utf-8").splitlines():
        if line.strip() and json.loads(line)["worth_publishing"]:
            positives += 1
    if written:
        print(f"正例 {positives}/{written} = {positives / written:.0%}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
