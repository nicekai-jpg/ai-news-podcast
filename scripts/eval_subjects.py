#!/usr/bin/env python3
"""主语标定金标评估：在冻结的 100 对样本上比几条「主体是否中心」的规则。

用法：
    python scripts/eval_subjects.py --gold data/eval/subject_gold_2026-11-25.jsonl \
        --events data/ocean/2026-11-25/events.json
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path


def rule_all(pair: dict) -> bool:
    return True


def rule_title(pair: dict) -> bool:
    return bool(pair.get("in_title"))


def rule_title_summary(pair: dict) -> bool:
    return bool(pair.get("in_title")) or (
        float(pair.get("weight") or 0) >= 0.9 and bool(pair.get("in_summary"))
    )


def rule_two_items(pair: dict) -> bool:
    return bool(pair.get("in_title")) or int(pair.get("n_item_titles") or 0) >= 2


def rule_one_item(pair: dict) -> bool:
    return bool(pair.get("in_title")) or int(pair.get("n_item_titles") or 0) >= 1


def rule_title_alias(pair: dict) -> bool:
    return bool(pair.get("in_title_alias"))


def rule_alias_title_or_summary(pair: dict) -> bool:
    return bool(pair.get("in_title_alias")) or bool(pair.get("in_summary_alias"))


def rule_alias_title_or_summary90(pair: dict) -> bool:
    return bool(pair.get("in_title_alias")) or (
        float(pair.get("weight") or 0) >= 0.9 and bool(pair.get("in_summary_alias"))
    )


def rule_title_alias_summary(pair: dict) -> bool:
    return bool(pair.get("in_title_alias")) or (
        float(pair.get("weight") or 0) >= 1.0 and bool(pair.get("in_summary_alias"))
    )


RULES = {
    "r0_all": rule_all,
    "r1_title": rule_title,
    "r2_title_or_summary": rule_title_summary,
    "r3_title_or_2items": rule_two_items,
    "r4_title_or_1item": rule_one_item,
    "r5_title_alias": rule_title_alias,
    "r6_alias_or_summary": rule_title_alias_summary,
    "r7_alias_title_any_summary": rule_alias_title_or_summary,
    "r8_alias_title_or_summary90": rule_alias_title_or_summary90,
}


def _bucket(weight: float) -> str:
    if weight >= 1.0:
        return "w1"
    if weight >= 0.9:
        return "w90"
    if weight >= 0.8:
        return "w80"
    return "wlow"


def population_weights(events_path: Path) -> dict[str, int]:
    events = json.loads(events_path.read_text(encoding="utf-8"))
    counts: Counter[str] = Counter()
    for event in events:
        for subject in event.get("labels", {}).get("subjects") or []:
            counts[_bucket(float(subject.get("weight") or 0))] += 1
    return dict(counts)


def evaluate(pairs: list[dict], pop: dict[str, int]) -> list[dict]:
    total = len(pairs)
    about_total = sum(1 for p in pairs if p["label"] == "about")
    share = {b: n / total for b, n in pop.items()}
    rows = []
    for name, rule in RULES.items():
        kept = [p for p in pairs if rule(p)]
        kept_about = sum(1 for p in kept if p["label"] == "about")
        # 分桶加权：样本每桶 25 条，按总体桶占比还原
        by_bucket = {}
        weighted_num = weighted_den = 0.0
        for b in ("w1", "w90", "w80", "wlow"):
            bucket_pairs = [p for p in pairs if _bucket(float(p["weight"])) == b]
            bucket_kept = [p for p in bucket_pairs if rule(p)]
            if not bucket_pairs:
                continue
            prec = (
                sum(1 for p in bucket_kept if p["label"] == "about") / len(bucket_kept)
                if bucket_kept
                else 0.0
            )
            by_bucket[b] = round(prec, 2)
            weighted_num += prec * share.get(b, 0.0)
            weighted_den += share.get(b, 0.0)
        rows.append(
            {
                "rule": name,
                "kept": len(kept),
                "precision_sample": round(kept_about / len(kept), 3) if kept else 0.0,
                "precision_weighted": round(weighted_num / weighted_den, 3)
                if weighted_den
                else 0.0,
                "recall_sample": round(kept_about / about_total, 3) if about_total else 0.0,
                "by_bucket": by_bucket,
            }
        )
    return rows


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gold", required=True)
    parser.add_argument("--events", required=True)
    args = parser.parse_args()
    pairs = [
        json.loads(line)
        for line in Path(args.gold).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    pop = population_weights(Path(args.events))
    print(f"样本 {len(pairs)} 条，总体桶分布 {pop}")
    print(f"样本里 about {sum(1 for p in pairs if p['label'] == 'about')}/{len(pairs)}")
    print(f"{'规则':24s} {'保留':>4s} {'样本P':>6s} {'加权P':>6s} {'样本R':>6s}  分桶P")
    for row in evaluate(pairs, pop):
        print(
            f"{row['rule']:24s} {row['kept']:4d} {row['precision_sample']:6.2f} "
            f"{row['precision_weighted']:6.2f} {row['recall_sample']:6.2f}  {row['by_bucket']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
