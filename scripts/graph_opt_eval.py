#!/usr/bin/env python3
"""图谱推荐三项优化的**写死候选矩阵**评测（统一驱动）。

矩阵（2^3 = 8 个变体，写死不中途改）：

    V0 现状                tax=off  heat=cumulative  score=sum_sqrt
    V1 只加技术节点        tax=on   heat=cumulative  score=sum_sqrt
    V2 只修近期热度        tax=off  heat=recent      score=sum_sqrt
    V3 只改打分            tax=off  heat=cumulative  score=max_entity
    V4 技术节点 + 近期热度  tax=on   heat=recent      score=sum_sqrt
    V5 技术节点 + 改打分    tax=on   heat=cumulative  score=max_entity
    V6 近期热度 + 改打分    tax=off  heat=recent      score=max_entity
    V7 三项全上            tax=on   heat=recent      score=max_entity

开发集：11-19 ~ 11-21（选方案）；留出集：11-22 ~ 11-23（只在定稿后跑一次）。
判分：池子金标 MiniMax 主口径 + DeepSeek 敏感性；A 规则基线从既有结果读取。

用法::

    uv run python scripts/graph_opt_eval.py --split dev \
        --out data/eval/pool_gold/graph_opt_dev.json
    uv run python scripts/graph_opt_eval.py --split holdout \
        --out data/eval/pool_gold/graph_opt_holdout.json
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ai_news_podcast.business.contracts import Event  # noqa: E402
from ai_news_podcast.business.kg.knowledge_graph import (  # noqa: E402
    EDGE_COOCCUR,
    EDGE_MENTION,
    EDGE_RELATION,
    KnowledgeGraph,
    build_day_graph,
)
from ai_news_podcast.business.pipeline.recommend_graph_service import (  # noqa: E402
    recommend_with_graph,
)
from ai_news_podcast.business.recommend.base import reference_time_for_day  # noqa: E402
from ai_news_podcast.business.recommend.config import RecommendConfig  # noqa: E402

OCEAN = ROOT / "data" / "ocean"
GOLD_DIR = ROOT / "data" / "eval" / "pool_gold"
WARMUP_START = "2026-11-09"
TOP = 15

DEV_DAYS = ["2026-11-19", "2026-11-20", "2026-11-21"]
HOLDOUT_DAYS = ["2026-11-22", "2026-11-23"]
ALL_DAYS = DEV_DAYS + HOLDOUT_DAYS

VARIANTS: dict[str, dict[str, Any]] = {
    "V0": {"tax": False, "recent_heat": False, "score_mode": "sum_sqrt"},
    "V1": {"tax": True, "recent_heat": False, "score_mode": "sum_sqrt"},
    "V2": {"tax": False, "recent_heat": True, "score_mode": "sum_sqrt"},
    "V3": {"tax": False, "recent_heat": False, "score_mode": "max_entity"},
    "V4": {"tax": True, "recent_heat": True, "score_mode": "sum_sqrt"},
    "V5": {"tax": True, "recent_heat": False, "score_mode": "max_entity"},
    "V6": {"tax": False, "recent_heat": True, "score_mode": "max_entity"},
    "V7": {"tax": True, "recent_heat": True, "score_mode": "max_entity"},
}

# 内容类型判据（写死，不随结果调整）：用 Stage-2 的 primary_topic。
TECH_TOPICS = frozenset({"technology", "product", "research", "hardware", "software"})
BUSINESS_TOPICS = frozenset({"business", "capital"})


def load_events(day: str) -> list[Event]:
    path = OCEAN / day / "events.json"
    if not path.is_file():
        return []
    return [Event.from_dict(row) for row in json.loads(path.read_text(encoding="utf-8"))]


def load_gold(path: Path) -> dict[str, bool]:
    gold: dict[str, bool] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if row.get("worth_publishing") is not None:
            gold[str(row["event_id"])] = bool(row["worth_publishing"])
    return gold


def build_day_graphs(days: list[str], *, include_taxonomy: bool) -> dict[str, KnowledgeGraph]:
    """按天建子图（缓存），由驱动逐日合并——保证评测某天时图里没有未来数据。"""
    result: dict[str, KnowledgeGraph] = {}
    for day in sorted(path.name for path in OCEAN.glob("*") if path.is_dir()):
        if day < WARMUP_START or day > days[-1]:
            continue
        result[day] = build_day_graph(
            [event.to_dict() for event in load_events(day)],
            day=day,
            include_taxonomy=include_taxonomy,
        )
    return result


def merge_day(graph: KnowledgeGraph, day_graph: KnowledgeGraph, *, day: str) -> None:
    """把一天的子图并进累积图（与 s3_pool_ab_eval.merge_into_graph 同口径）。"""
    for edge in day_graph.edges.values():
        node = day_graph.nodes.get(edge.head_id)
        tail = day_graph.nodes.get(edge.tail_id)
        if edge.edge_type == EDGE_MENTION:
            graph.add_mention(
                edge.head_id,
                node.name if node else edge.head_id,
                edge.tail_id,
                day=day,
                kind=node.kind if node else "company",
            )
        elif edge.edge_type == EDGE_COOCCUR:
            graph.add_cooccur(
                edge.head_id,
                node.name if node else edge.head_id,
                edge.tail_id,
                tail.name if tail else edge.tail_id,
                day=day,
            )
        elif edge.edge_type == EDGE_RELATION:
            graph.add_relation(
                edge.head_id,
                node.name if node else edge.head_id,
                edge.tail_id,
                tail.name if tail else edge.tail_id,
                edge.relation,
                day=day,
            )


def topic_mix(picked: list[str], by_id: dict[str, Event]) -> dict[str, int]:
    counts = Counter()
    for event_id in picked:
        topic = by_id[event_id].labels.primary_topic
        if topic in TECH_TOPICS:
            counts["tech"] += 1
        elif topic in BUSINESS_TOPICS:
            counts["business"] += 1
        else:
            counts["other"] += 1
    return dict(counts)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=("dev", "holdout", "all"), default="dev")
    ap.add_argument("--out", default="")
    ap.add_argument("--only", default="", help="只跑指定变体（逗号分隔），用于单天体检")
    args = ap.parse_args(argv)

    days = {"dev": DEV_DAYS, "holdout": HOLDOUT_DAYS, "all": ALL_DAYS}[args.split]
    config = RecommendConfig.load(ROOT / "config" / "recommend_v3.yaml")
    keywords = list(config.recall.ai_text_keywords)
    golds = {
        "MiniMax": load_gold(GOLD_DIR / "labels_j2_minimax_official.jsonl"),
        "DeepSeek": load_gold(GOLD_DIR / "labels_j1_deepseek.jsonl"),
    }
    variants = {key: VARIANTS[key] for key in args.only.split(",")} if args.only else VARIANTS

    events_by_day = {day: load_events(day) for day in days}
    by_id = {event.event_id: event for evs in events_by_day.values() for event in evs}
    day_graphs = {
        False: build_day_graphs(days, include_taxonomy=False),
        True: build_day_graphs(days, include_taxonomy=True),
    }
    print(f"按天建图：普通 {len(day_graphs[False])} 天 / 含词表 {len(day_graphs[True])} 天")

    picks: dict[str, dict[str, list[str]]] = {}
    for name, options in variants.items():
        graph = KnowledgeGraph()
        picks[name] = {}
        for day in sorted(day_graphs[options["tax"]]):
            merge_day(graph, day_graphs[options["tax"]][day], day=day)
            if day not in days:
                continue
            result = recommend_with_graph(
                events_by_day[day],
                graph,
                limit=TOP,
                ai_text_keywords=tuple(keywords),
                reference_time=reference_time_for_day(day),
                recent_heat=options["recent_heat"],
                skip_taxonomy_seeds=options["tax"],
                score_mode=options["score_mode"],
            )
            picks[name][day] = [row.event_id for row in result.shortlist]
        print(f"{name} 跑完：{len(days)} 天")

    report: dict[str, Any] = {"split": args.split, "days": days, "variants": {}}
    for name, per_day in picks.items():
        flat = [event_id for day in days for event_id in per_day[day]]
        row: dict[str, Any] = {
            "options": variants[name],
            "slots": len(flat),
            "topic_mix": topic_mix(flat, by_id),
            "judges": {},
        }
        for judge, gold in golds.items():
            hits = sum(1 for event_id in flat if gold.get(event_id))
            judged = sum(1 for event_id in flat if gold.get(event_id) is not None)
            by_day = {
                day: sum(1 for event_id in per_day[day] if gold.get(event_id)) for day in days
            }
            top5 = sum(1 for day in days for event_id in per_day[day][:5] if gold.get(event_id))
            row["judges"][judge] = {
                "p_at_15": round(hits / max(1, judged), 3),
                "positive": hits,
                "judged": judged,
                "by_day": by_day,
                "p_at_5": round(top5 / (5 * len(days)), 3),
            }
        report["variants"][name] = row

    header = f"{'变体':<4} {'技术节点':<8} {'近期热度':<8} {'打分':<10} {'P@15':>6} {'P@5':>6} {'正例':>5} {'技术/商业/其他':>14}"
    print("\n" + header)
    for name, row in report["variants"].items():
        opt = row["options"]
        j = row["judges"]["MiniMax"]
        mix = row["topic_mix"]
        print(
            f"{name:<4} {opt['tax']!s:<8} {opt['recent_heat']!s:<8} "
            f"{opt['score_mode']:<10} {j['p_at_15']:>6} {j['p_at_5']:>6} "
            f"{j['positive']:>5} {mix.get('tech', 0)}/{mix.get('business', 0)}/{mix.get('other', 0):>6}"
        )
    print("\n逐日正例（MiniMax）：")
    for name, row in report["variants"].items():
        print(f"  {name}: {list(row['judges']['MiniMax']['by_day'].values())}")

    if args.out:
        out = ROOT / args.out
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"\n已写 {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
