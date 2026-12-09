#!/usr/bin/env python3
"""把「按天分开跑」的 A/B 评测结果合并成一份，并按两套判分金标出表。

为什么要按天跑：`s3_pool_ab_eval.py --with-full` 里一次 rubric 调用要判 20 条候选，
官方接口实测 4~5 分钟；并池（`--with-b-recall`）一次要判 32~35 条，会超 600s 或返回
被截断的 JSON。所以 LLM 相关的跑法一律按天拆开（可并行、可单天重试），再用这个脚本合并。

用法::

    uv run python scripts/merge_day_evals.py \
        --days 2026-11-19 2026-11-20 2026-11-21 2026-11-22 2026-11-23 \
        --pattern "data/eval/pool_gold/ab_dayfull_{day}.json" \
        --out data/eval/pool_gold/ab_full_recall_minimaxgold.json
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]


def _load_eval_module() -> Any:
    spec = importlib.util.spec_from_file_location(
        "s3_pool_ab_eval", ROOT / "scripts/s3_pool_ab_eval.py"
    )
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _print_summary(summary: dict[str, Any], label: str, gold: dict[str, bool]) -> None:
    print(f"\n== 金标（{label}）：可判 {len(gold)} 条，正例 {sum(gold.values())} 条")
    print(f"{'方法':<10} {'P@15':>12}  {'槽位':>4}  {'未标':>4}  逐日正例")
    for method, row in summary["methods"].items():
        hits, judged = row["positive"], row["judged"]
        print(
            f"{method:<10} {hits:>4}/{judged:<4}="
            f"{hits / max(1, judged):.3f}  {row['picked']:>4}  {row['unlabeled']:>4}  "
            f"{list(row['by_day'].values())}"
        )


def _print_precision(
    results: dict[str, dict[str, Any]], days: list[str], gold: dict[str, bool]
) -> None:
    for method in results[days[0]]:
        if method.startswith("_"):
            continue
        for k in (5, 8):
            hit = slots = 0
            for day in days:
                for item in results[day].get(method, []):
                    if item["rank"] > k:
                        continue
                    verdict = gold.get(item["event_id"])
                    if verdict is None:
                        continue
                    slots += 1
                    hit += 1 if verdict else 0
            if slots:
                print(f"   {method:<10} P@{k}={hit}/{slots}={hit / slots:.3f}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--days", nargs="+", required=True)
    parser.add_argument("--pattern", required=True, help="单日结果路径模板，用 {day} 占位")
    parser.add_argument("--out", default="")
    parser.add_argument(
        "--gold",
        nargs="+",
        default=["data/eval/pool_gold/labels_j2_minimax_official.jsonl"],
        help="主口径金标；表里另用 DeepSeek 金标做一行敏感性",
    )
    parser.add_argument(
        "--sensitivity-gold",
        default="data/eval/pool_gold/labels_j1_deepseek.jsonl",
    )
    args = parser.parse_args(argv)

    module = _load_eval_module()
    results: dict[str, dict[str, Any]] = {}
    for day in args.days:
        path = ROOT / args.pattern.format(day=day)
        if not path.is_file():
            raise SystemExit(f"缺少单日结果：{path}")
        payload = json.loads(path.read_text(encoding="utf-8"))
        results[day] = payload["results"][day]

    golds = {"主口径": module.load_gold([ROOT / p for p in args.gold])}
    if args.sensitivity_gold:
        golds["敏感性"] = module.load_gold([ROOT / args.sensitivity_gold])
    for label, gold in golds.items():
        summary = module.summarize(results, gold, args.days)
        _print_summary(summary, label, gold)
        _print_precision(results, args.days, gold)

    if args.out:
        merged = {
            "summary": module.summarize(results, golds["主口径"], args.days),
            "results": results,
        }
        out = ROOT / args.out
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(merged, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"\n已写 {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
