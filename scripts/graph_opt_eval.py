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
SEVENTEEN_DAYS = sorted(
    path.name for path in OCEAN.glob("*") if path.is_dir() and path.name >= WARMUP_START
)

# 第四轮矩阵：建图层口径改造（生产边全开；默认=现状）
GRAPH_FIX_MATRIX: dict[str, dict[str, Any]] = {
    "F0": {},  # 现状
    "F1": {"relation_min_days": 2},  # 关系边要 2 天印证
    "F2": {"relation_min_days": 3},  # 关系边要 3 天印证
    "F3": {"cooccur_by_days": True},  # 共现按天计数
    "F4": {"relation_min_days": 2, "cooccur_by_days": True},
    "F5": {"relation_min_days": 3, "cooccur_by_days": True},
}

# 第二轮矩阵（生产口径：关系边开；逐条动，默认=现状写死在这里）
# 第三轮矩阵：真实产品节点（对象词典）+ 已知候选 P3
OBJECT_MATRIX: dict[str, dict[str, Any]] = {
    "Q0": {},  # 生产基线（关系边开）
    "Q1": {"objects": True},  # 只加真实产品节点
    "Q2": {"objects": True, "relation_weight": 1.0},  # 产品节点 + P3
}

PRODUCTION_MATRIX: dict[str, dict[str, Any]] = {
    "P0": {},
    "P1": {"min_cooccur": 5},
    "P2": {"min_cooccur": 8},
    "P3": {"relation_weight": 1.0},
    "P4": {"relation_weight": 6.0},
    "P5": {"ppr_alpha": 0.60},
    "P6": {"ppr_alpha": 0.95},
    "P7": {"max_seeds": 30, "max_seeds_per_entity": 2},
}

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


def _read_lines(path: Path) -> list[str]:
    """金标超过仓库 2MB 上限，17 天那份以 gzip 落盘。"""
    if path.name.endswith(".gz"):
        import gzip

        with gzip.open(path, "rt", encoding="utf-8") as handle:
            return handle.readlines()
    return path.read_text(encoding="utf-8").splitlines()


def load_gold(path: Path) -> dict[str, bool]:
    gold: dict[str, bool] = {}
    lines = _read_lines(path)
    for line in lines:
        row = json.loads(line)
        if row.get("worth_publishing") is not None:
            gold[str(row["event_id"])] = bool(row["worth_publishing"])
    return gold


def build_day_graphs(
    days: list[str],
    *,
    include_taxonomy: bool,
    include_relations: bool,
    object_defs: list[dict[str, Any]] | None = None,
) -> dict[str, KnowledgeGraph]:
    """按天建子图（缓存），由驱动逐日合并——保证评测某天时图里没有未来数据。

    ``include_relations`` 打开时和生产 v3_runner_service 同口径：从当天 items.json
    抽高置信关系，作为实体间的关系边。之前所有 A/B 实验都没带这一步。
    """
    result: dict[str, KnowledgeGraph] = {}
    lex = parser = None
    if include_relations:
        from ai_news_podcast.business.kg.entity_relations import (
            extract_relations,
            load_company_parser,
        )
        from ai_news_podcast.business.kg.lexicon import KGlexicon

        lex = KGlexicon.load(ROOT / "config" / "nlp")
        parser = load_company_parser(lex)
        if parser is None:
            raise SystemExit("关系抽取解析器不可用，无法按生产口径建图")
    for day in sorted(path.name for path in OCEAN.glob("*") if path.is_dir()):
        if day < WARMUP_START or day > days[-1]:
            continue
        relations: list[dict[str, Any]] = []
        if include_relations and parser is not None:
            cache = GOLD_DIR / f"relations_{day}.json"
            if cache.is_file():
                relations = json.loads(cache.read_text(encoding="utf-8"))
            else:
                items = json.loads((OCEAN / day / "items.json").read_text(encoding="utf-8"))
                items = [row for row in items if not str(row.get("dup_of") or "")]
                extracted = extract_relations(items, lexicon=lex, parser=parser)
                relations = [row.to_dict() for row in extracted.relations]
                cache.write_text(json.dumps(relations, ensure_ascii=False), encoding="utf-8")
            print(f"  {day} 关系 {len(relations)} 条", flush=True)
        result[day] = build_day_graph(
            [event.to_dict() for event in load_events(day)],
            relations=relations,
            day=day,
            include_taxonomy=include_taxonomy,
            object_defs=object_defs or (),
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


def _load_object_defs(matrix: str, path: Path) -> list[dict[str, Any]]:
    if matrix != "objects":
        return []
    import yaml

    return list(yaml.safe_load(path.read_text(encoding="utf-8"))["objects"])


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=("dev", "holdout", "all", "17day"), default="dev")
    ap.add_argument("--out", default="")
    ap.add_argument("--only", default="", help="只跑指定变体（逗号分隔），用于单天体检")
    ap.add_argument("--matrix", choices=("ab", "production", "objects", "graphfix"), default="ab")
    ap.add_argument("--objects-file", default="config/nlp/objects.yaml")
    ap.add_argument(
        "--relations",
        action="store_true",
        help="按生产口径从 items.json 抽关系边（旧实验没带，结果不可直接比）",
    )
    args = ap.parse_args(argv)

    days = {
        "dev": DEV_DAYS,
        "holdout": HOLDOUT_DAYS,
        "all": ALL_DAYS,
        "17day": SEVENTEEN_DAYS,
    }[args.split]
    config = RecommendConfig.load(ROOT / "config" / "recommend_v3.yaml")
    keywords = list(config.recall.ai_text_keywords)
    gold_files = {
        "MiniMax": "labels_j2_minimax_official.jsonl",
        "DeepSeek": "labels_j1_deepseek.jsonl",
    }
    if args.split == "17day":
        gold_files = {"MiniMax17": "labels_17day_minimax.jsonl.gz"}
    golds = {name: load_gold(GOLD_DIR / filename) for name, filename in gold_files.items()}
    matrix = {
        "ab": VARIANTS,
        "production": PRODUCTION_MATRIX,
        "objects": OBJECT_MATRIX,
        "graphfix": GRAPH_FIX_MATRIX,
    }[args.matrix]
    variants = {key: matrix[key] for key in args.only.split(",")} if args.only else matrix
    object_defs = _load_object_defs(args.matrix, ROOT / args.objects_file)

    events_by_day = {day: load_events(day) for day in days}
    by_id = {event.event_id: event for evs in events_by_day.values() for event in evs}
    needed_tax = {options.get("tax", False) for options in variants.values()}
    needed_objects = {options.get("objects", False) for options in variants.values()}
    day_graphs = {
        (tax_flag, obj_flag): build_day_graphs(
            days,
            include_taxonomy=tax_flag,
            include_relations=args.relations,
            object_defs=object_defs if obj_flag else None,
        )
        for tax_flag in sorted(needed_tax)
        for obj_flag in sorted(needed_objects)
    }
    print(
        f"按天建图：{'/'.join(str(len(g)) for g in day_graphs.values())} 天；"
        f"关系边={'开' if args.relations else '关'}",
        flush=True,
    )

    picks: dict[str, dict[str, list[str]]] = {}
    for name, options in variants.items():
        graph = KnowledgeGraph()
        picks[name] = {}
        key = (options.get("tax", False), options.get("objects", False))
        for day in sorted(day_graphs[key]):
            merge_day(graph, day_graphs[key][day], day=day)
            if day not in days:
                continue
            result = recommend_with_graph(
                events_by_day[day],
                graph,
                limit=TOP,
                ai_text_keywords=tuple(keywords),
                reference_time=reference_time_for_day(day),
                recent_heat=options.get("recent_heat", False),
                skip_taxonomy_seeds=options.get("tax", False),
                score_mode=options.get("score_mode", "sum_sqrt"),
                min_cooccur=options.get("min_cooccur", 3),
                relation_weight=options.get("relation_weight", 3.0),
                ppr_alpha=options.get("ppr_alpha", 0.85),
                max_seeds=options.get("max_seeds", 60),
                max_seeds_per_entity=options.get("max_seeds_per_entity", 3),
                relation_min_days=options.get("relation_min_days", 0),
                cooccur_by_days=options.get("cooccur_by_days", False),
            )
            picks[name][day] = [row.event_id for row in result.shortlist]
        print(f"{name} 跑完：{len(days)} 天")

    report: dict[str, Any] = {
        "split": args.split,
        "days": days,
        "with_relations": args.relations,
        "matrix": args.matrix,
        "variants": {},
    }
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

    _print_table(report)
    if args.out:
        out = ROOT / args.out
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"\n已写 {out}")
    return 0


def _print_table(report: dict[str, Any]) -> None:
    print("\n变体  参数                                   P@15   P@5  正例  技术/商业/其他")
    for name, row in report["variants"].items():
        opt = row["options"]
        j = next(iter(row["judges"].values()))
        mix = row["topic_mix"]
        knobs = ",".join(f"{key}={value}" for key, value in opt.items()) or "默认"
        print(
            f"{name:<4} {knobs:<38} {j['p_at_15']:>5} {j['p_at_5']:>5} "
            f"{j['positive']:>4}  {mix.get('tech', 0)}/{mix.get('business', 0)}/"
            f"{mix.get('other', 0)}"
        )
    print("\n逐日正例（主判分）：")
    for name, row in report["variants"].items():
        print(f"  {name}: {list(next(iter(row['judges'].values()))['by_day'].values())}")


if __name__ == "__main__":
    raise SystemExit(main())
