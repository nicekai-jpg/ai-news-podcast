#!/usr/bin/env python3
"""B 只出候选、A 把关的补位评测（统一驱动，候选矩阵写死）。

```
C0 A 基线（A 漏斗 top15，规则精排）
C1 A 漏斗 + B 过闸门候选，规则精排，top15
C2 同 C1，但用 A 的 LLM rubric 判全池
C3 同 C2，B 候选每天最多 2 条
C4 同 C2，B 候选每天最多 4 条
```

判分按天缓存，C2/C3/C4 共用；LLM 调用 12 条一块、失败重试 2 次，
仍失败则该天记降级，不偷偷当成功。

用法::

    uv run python scripts/b_recall_gate_eval.py --days 2026-11-19 ... \
        --gold data/eval/pool_gold/labels_17day_minimax.jsonl.gz \
        --with-llm --out data/eval/pool_gold/b_recall_gate.json
"""

from __future__ import annotations

import argparse
import gzip
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ai_news_podcast.business.contracts import Event  # noqa: E402
from ai_news_podcast.business.kg.knowledge_graph import KnowledgeGraph  # noqa: E402
from ai_news_podcast.business.pipeline.recommend_graph_service import (  # noqa: E402
    recommend_with_graph,
)
from ai_news_podcast.business.recommend.base import reference_time_for_day  # noqa: E402
from ai_news_podcast.business.recommend.coarse import coarse_rank  # noqa: E402
from ai_news_podcast.business.recommend.config import RecommendConfig  # noqa: E402
from ai_news_podcast.business.recommend.fine import apply_judgements, score_events  # noqa: E402
from ai_news_podcast.business.recommend.recall import recall_events  # noqa: E402
from ai_news_podcast.business.recommend.rerank import rerank  # noqa: E402

OCEAN = ROOT / "data" / "ocean"
GOLD_DIR = ROOT / "data" / "eval" / "pool_gold"
WARMUP_START = "2026-11-09"
TOP = 15
CHUNK = 12

VARIANTS = ("C0", "C1", "C2", "C3", "C4")


def _load_module(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


GRAPH_EVAL = _load_module("graph_opt_eval", ROOT / "scripts" / "graph_opt_eval.py")
S3_EVAL = _load_module("s3_pool_ab_eval", ROOT / "scripts" / "s3_pool_ab_eval.py")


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


def _judge_day(
    day: str,
    pool: list[Event],
    config: RecommendConfig,
    *,
    cache_dir: Path,
    with_llm: bool,
) -> tuple[dict[str, Any], bool]:
    """判全池，按天缓存；返回 (judgements, 是否成功)。"""
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache = cache_dir / f"judge_{day}.json"
    if cache.is_file():
        return json.loads(cache.read_text(encoding="utf-8")), True
    if not with_llm:
        return {}, False

    judge = S3_EVAL.build_llm_judge(
        "https://api.minimaxi.com/v1",
        "MiniMax-M3.1-Flash",
        "MINIMAX_API_KEY",
    )
    judgements: dict[str, Any] = {}
    for start in range(0, len(pool), CHUNK):
        batch = pool[start : start + CHUNK]
        for attempt in range(3):
            try:
                got = judge(batch) or {}
                if got:
                    judgements.update(got)
                    break
            except Exception as exc:
                print(f"  {day} 第 {attempt + 1} 次判分失败: {type(exc).__name__}", flush=True)
        else:
            print(f"  {day} 分块 {start // CHUNK} 三次都失败，该天降级为规则分", flush=True)
            return {}, False
    if not judgements:
        return {}, False
    cache.write_text(json.dumps(judgements, ensure_ascii=False), encoding="utf-8")
    return judgements, True


def _rerank_scored(
    scored: list[Any], config: RecommendConfig, reference: Any, limit: int
) -> list[str]:
    return [
        item.event.event_id
        for item in rerank(scored, config.rerank, reference_time=reference)[:limit]
    ]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", nargs="+", required=True)
    ap.add_argument("--gold", required=True)
    ap.add_argument("--with-llm", action="store_true")
    ap.add_argument("--judge-cache", default="data/eval/pool_gold/judge_cache")
    ap.add_argument("--out", required=True)
    ap.add_argument("--group", type=int, default=0, help="并行分片编号（0=不分片）")
    ap.add_argument("--groups", type=int, default=1)
    args = ap.parse_args(argv)

    days = sorted(args.days)
    if args.groups > 1:
        days = [day for index, day in enumerate(days) if index % args.groups == args.group]
    config = RecommendConfig.load(ROOT / "config" / "recommend_v3.yaml")
    keywords = list(config.recall.ai_text_keywords)
    gold = load_gold(ROOT / args.gold)
    cache_dir = ROOT / args.judge_cache

    events_by_day = {day: GRAPH_EVAL.load_events(day) for day in days}
    by_id = {e.event_id: e for evs in events_by_day.values() for e in evs}
    day_graphs = GRAPH_EVAL.build_day_graphs(days, include_taxonomy=False, include_relations=True)
    graph = KnowledgeGraph()
    picks: dict[str, dict[str, list[str]]] = {}
    day_details: dict[str, Any] = {}
    llm_ok: dict[str, bool] = {}
    report: dict[str, Any] = {"days": days, "gold": args.gold, "with_llm": args.with_llm}

    for day in sorted(day_graphs):
        GRAPH_EVAL.merge_day(graph, day_graphs[day], day=day)
        if day not in days:
            continue
        _run_day(
            day,
            events_by_day[day],
            by_id,
            graph,
            config,
            keywords,
            cache_dir,
            args.with_llm,
            picks,
            day_details,
            llm_ok,
        )
    out_path = ROOT / args.out.format(group=args.group)
    _summarize(report, days, picks, day_details, gold, llm_ok, args, out_path=out_path)
    return 0


def _run_day(
    day: str,
    events: list[Event],
    by_id: dict[str, Event],
    graph: KnowledgeGraph,
    config: RecommendConfig,
    keywords: list[str],
    cache_dir: Path,
    with_llm: bool,
    picks: dict[str, dict[str, list[str]]],
    day_details: dict[str, Any],
    llm_ok: dict[str, bool],
) -> None:
    reference = reference_time_for_day(day)

    recalled = recall_events(events, config.recall, reference_time=reference)
    coarse = coarse_rank(recalled, config.coarse, reference_time=reference)
    a_pool = [candidate.event for candidate in coarse.candidates]
    a_ids = {event.event_id for event in a_pool}

    b = recommend_with_graph(
        events, graph, limit=TOP, ai_text_keywords=tuple(keywords), reference_time=reference
    )
    new = [
        by_id[entry.event_id]
        for entry in b.shortlist
        if entry.event_id not in a_ids and entry.event_id in by_id
    ]
    gated_recalled = recall_events(new, config.recall, reference_time=reference)
    gated = [
        candidate.event
        for candidate in coarse_rank(
            gated_recalled, config.coarse, reference_time=reference
        ).candidates
    ]
    gated_ids = {event.event_id for event in gated}

    pool = a_pool + gated
    judgements, ok = _judge_day(day, pool, config, cache_dir=cache_dir, with_llm=with_llm)
    llm_ok[day] = ok
    if judgements:
        judged = apply_judgements(score_events(pool, config.fine), judgements, config.fine)
    else:
        judged = score_events(pool, config.fine)

    a_scored = [item for item in judged if item.event.event_id in a_ids]
    g_scored = [item for item in judged if item.event.event_id in gated_ids]
    base_ids = _rerank_scored(score_events(a_pool, config.fine), config, reference, TOP)

    variants: dict[str, list[str]] = {}
    variants["C0"] = base_ids
    variants["C1"] = _rerank_scored(score_events(pool, config.fine), config, reference, TOP)
    variants["C2"] = _rerank_scored(judged, config, reference, TOP)
    variants["C3"] = _rerank_scored(a_scored + g_scored[:2], config, reference, TOP)
    variants["C4"] = _rerank_scored(a_scored + g_scored[:4], config, reference, TOP)
    for name in VARIANTS:
        picks.setdefault(name, {})[day] = variants[name]
    day_details[day] = {
        "a_pool": len(a_pool),
        "b_new": len(new),
        "b_gated": len(gated),
        "b_in_top15": {
            name: sum(1 for event_id in variants[name] if event_id in gated_ids)
            for name in VARIANTS
        },
        "llm_ok": ok,
    }
    print(
        f"{day}: A候选{len(a_pool)} B新增{len(new)} 过闸门{len(gated)} "
        f"LLM={'OK' if ok else '降级'} 进榜={day_details[day]['b_in_top15']}",
        flush=True,
    )


def _summarize(
    report: dict[str, Any],
    days: list[str],
    picks: dict[str, dict[str, list[str]]],
    day_details: dict[str, Any],
    gold: dict[str, bool],
    llm_ok: dict[str, bool],
    args: Any,
    *,
    out_path: Path,
) -> None:
    report.update(
        days=days,
        gold=args.gold,
        with_llm=args.with_llm,
        day_details=day_details,
    )
    report["variants"] = {}
    for name in VARIANTS:
        flat = [event_id for day in days for event_id in picks[name][day]]
        hits = sum(1 for event_id in flat if gold.get(event_id))
        judged_n = sum(1 for event_id in flat if gold.get(event_id) is not None)
        report["variants"][name] = {
            "p_at_15": round(hits / max(1, judged_n), 3),
            "positive": hits,
            "judged": judged_n,
            "b_in_top15": sum(day_details[day]["b_in_top15"][name] for day in days),
            "by_day": {
                day: sum(1 for event_id in picks[name][day] if gold.get(event_id)) for day in days
            },
        }
    print("\n变体  P@15      正例/已判  B进榜  逐日正例")
    for name, row in report["variants"].items():
        print(
            f"{name:<4} {row['p_at_15']:<8} {row['positive']:>3}/{row['judged']:<4} "
            f"{row['b_in_top15']:>4}   {list(row['by_day'].values())}"
        )
    print(f"\nLLM 判分成功 {sum(llm_ok.values())}/{len(days)} 天")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"已写 {out_path}")


if __name__ == "__main__":
    raise SystemExit(main())
