#!/usr/bin/env python3
"""A（纯规则，无 LLM）vs B（纯图，无 LLM）在同一份金标上的公平对比。

两条路线都不调 LLM；同一进程、同一份 17 天金标、同一参考时间、各取 top15：

    A：召回 → 粗排 → 规则精排 → 重排
    B：生产标注图（带 relations）→ Personalized PageRank → top15

用法::

    uv run python scripts/a_vs_b_no_llm.py \
        --days $(ls data/ocean | tr '\\n' ' ') \
        --gold data/eval/pool_gold/labels_17day_minimax.jsonl.gz \
        --out data/eval/pool_gold/a_vs_b_no_llm.json
"""

from __future__ import annotations

import argparse
import gzip
import importlib.util
import json
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]


def _load(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


S3 = _load("s3", ROOT / "scripts" / "s3_pool_ab_eval.py")
GE = _load("ge", ROOT / "scripts" / "graph_opt_eval.py")

from ai_news_podcast.business.kg.knowledge_graph import KnowledgeGraph  # noqa: E402
from ai_news_podcast.business.pipeline.recommend_graph_service import (  # noqa: E402
    recommend_with_graph,
)
from ai_news_podcast.business.recommend.base import reference_time_for_day  # noqa: E402
from ai_news_podcast.business.recommend.coarse import coarse_rank  # noqa: E402
from ai_news_podcast.business.recommend.config import RecommendConfig  # noqa: E402
from ai_news_podcast.business.recommend.fine import score_events  # noqa: E402
from ai_news_podcast.business.recommend.recall import recall_events  # noqa: E402
from ai_news_podcast.business.recommend.rerank import rerank  # noqa: E402

TECH = frozenset({"technology", "product", "research", "hardware", "software"})
BUSINESS = frozenset({"business", "capital"})


def load_gold(path: Path) -> dict[str, bool]:
    if path.name.endswith(".gz"):
        with gzip.open(path, "rt", encoding="utf-8") as handle:
            lines = handle.readlines()
    else:
        lines = path.read_text(encoding="utf-8").splitlines()
    gold: dict[str, bool] = {}
    for line in lines:
        row = json.loads(line)
        if row.get("worth_publishing") is not None:
            gold[str(row["event_id"])] = bool(row["worth_publishing"])
    return gold


def a_rules(events: list[Any], config: RecommendConfig, day: str) -> list[str]:
    reference = reference_time_for_day(day)
    recalled = recall_events(events, config.recall, reference_time=reference)
    coarse = coarse_rank(recalled, config.coarse, reference_time=reference)
    scored = score_events([item.event for item in coarse.candidates], config.fine)
    return [
        item.event.event_id for item in rerank(scored, config.rerank, reference_time=reference)[:15]
    ]


def b_graph(
    events: list[Any], graph: KnowledgeGraph, config: RecommendConfig, day: str, keywords: list[str]
) -> list[str]:
    result = recommend_with_graph(
        events,
        graph,
        limit=15,
        ai_text_keywords=tuple(keywords),
        reference_time=reference_time_for_day(day),
    )
    return [row.event_id for row in result.shortlist]


def score(picked: list[str], gold: dict[str, bool]) -> dict[str, Any]:
    hits = sum(1 for event_id in picked if gold.get(event_id))
    judged = sum(1 for event_id in picked if gold.get(event_id) is not None)
    return {
        "p_at_15": round(hits / max(1, judged), 3),
        "positive": hits,
        "judged": judged,
        "slots": len(picked),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", nargs="+", required=True)
    ap.add_argument("--gold", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)

    days = sorted(args.days)
    gold = load_gold(ROOT / args.gold)
    config = RecommendConfig.load(ROOT / "config" / "recommend_v3.yaml")
    keywords = list(config.recall.ai_text_keywords)

    events_by_day = {day: S3.load_events(day) for day in days}
    id_to_event = {e.event_id: e for evs in events_by_day.values() for e in evs}
    day_graphs = GE.build_day_graphs(days, include_taxonomy=False, include_relations=True)
    graph = KnowledgeGraph()
    picks: dict[str, dict[str, list[str]]] = {"a_rules": {}, "b_graph": {}}

    for day in sorted(day_graphs):
        GE.merge_day(graph, day_graphs[day], day=day)
        if day not in days:
            continue
        picks["a_rules"][day] = a_rules(events_by_day[day], config, day)
        picks["b_graph"][day] = b_graph(events_by_day[day], graph, config, day, keywords)

    report: dict[str, Any] = {"days": days, "gold": args.gold, "variants": {}}
    for name in ("a_rules", "b_graph"):
        flat = [event_id for day in days for event_id in picks[name][day]]
        row = score(flat, gold)
        row["by_day"] = {
            day: sum(1 for event_id in picks[name][day] if gold.get(event_id)) for day in days
        }
        counts = Counter()
        for event_id in flat:
            topic = id_to_event[event_id].labels.primary_topic
            counts["tech" if topic in TECH else "business" if topic in BUSINESS else "other"] += 1
        row["topic_mix"] = dict(counts)
        report["variants"][name] = row

    a_ids = {event_id for day in days for event_id in picks["a_rules"][day]}
    b_ids = {event_id for day in days for event_id in picks["b_graph"][day]}
    report["overlap"] = {
        "a_unique": len(a_ids),
        "b_unique": len(b_ids),
        "intersection": len(a_ids & b_ids),
        "union_positive": sum(1 for event_id in a_ids | b_ids if gold.get(event_id)),
        "a_positive": sum(1 for event_id in a_ids if gold.get(event_id)),
        "b_positive": sum(1 for event_id in b_ids if gold.get(event_id)),
    }

    for name, row in report["variants"].items():
        print(
            f"{name:<8} P@15={row['p_at_15']} 正例={row['positive']}/{row['judged']} "
            f"内容={row['topic_mix']}"
        )
    print(
        f"并集正例={report['overlap']['union_positive']} "
        f"A={report['overlap']['a_positive']} B={report['overlap']['b_positive']} "
        f"交集={report['overlap']['intersection']}"
    )
    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"已写 {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
