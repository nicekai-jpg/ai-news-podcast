#!/usr/bin/env python3
"""用「每日新闻池金标」对比 S3 方案 A 与方案 B（统一标尺）。

背景（2026-12-07）：
之前的 A/B 对比让 A 当标尺、B 还只吃文章级伪事件，口径不对等。这里改为：
1. 标尺 = 池子金标（某天 events.json 的全部事件都判过 worth_publishing，
   由 `scripts/label_pool_gold.py` 产出）；
2. 两套方案从**同一个池子**里各取 top15；
3. 打分只跟池子金标比，不再互相当标尺。

四种跑法（都不写生产数据，图在内存里建）：

    a_rules   A 全漏斗（召回→粗排→精排，不调 LLM）
    a_full    A 全漏斗 + LLM rubric 精排（生产口径，需 MINIMAX_API_KEY）
    b_pool    B：全池事件直接图谱传播排序（= 当前生产的 graph 模式）
    b_funnel  A 的召回+粗排 → 图谱分当精排 → 自己重排（方案 B 的正确形态）

用法：
    uv run python scripts/s3_pool_ab_eval.py --days 2026-11-19 2026-11-20 \
        --out data/eval/pool_gold/ab_pool.json [--with-full] [--with-b-recall]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ai_news_podcast.business.contracts import Event  # noqa: E402
from ai_news_podcast.business.kg.knowledge_graph import (  # noqa: E402
    GraphEdge,
    GraphNode,
    KnowledgeGraph,
    build_day_graph,
)
from ai_news_podcast.business.pipeline.recommend_graph_service import (  # noqa: E402
    recommend_with_graph,
)
from ai_news_podcast.business.recommend.base import reference_time_for_day  # noqa: E402
from ai_news_podcast.business.recommend.coarse import coarse_rank  # noqa: E402
from ai_news_podcast.business.recommend.config import RecommendConfig  # noqa: E402
from ai_news_podcast.business.recommend.fine import score_events  # noqa: E402
from ai_news_podcast.business.recommend.recall import recall_events  # noqa: E402
from ai_news_podcast.business.recommend.rerank import rerank  # noqa: E402
from ai_news_podcast.business.recommend.service import recommend  # noqa: E402

OCEAN = ROOT / "data" / "ocean"
GRAPH_WARMUP_START = "2026-11-09"  # 图从最早有数据的日期开始累积
TOP = 15


def load_events(day: str) -> list[Event]:
    path = OCEAN / day / "events.json"
    if not path.is_file():
        return []
    return [Event.from_dict(row) for row in json.loads(path.read_text(encoding="utf-8"))]


def load_graph_file(path: Path) -> KnowledgeGraph:
    """读 `build_spacy_event_graph.py` 产出的图谱（节点/边都带 day）。"""
    payload = json.loads(path.read_text(encoding="utf-8"))
    graph = KnowledgeGraph()
    for row in payload.get("nodes", []):
        node = GraphNode.from_dict(row)
        graph.nodes[node.node_id] = node
    for row in payload.get("edges", []):
        edge = GraphEdge.from_dict(row)
        graph.edges[edge.key] = edge
    return graph


def merge_into_graph(graph: KnowledgeGraph, events: list[Event], day: str) -> None:
    """把一天的事件并进内存图（不落盘，避免污染生产 data/graph）。"""
    day_graph = build_day_graph([event.to_dict() for event in events], day=day)
    for edge in day_graph.edges.values():
        if edge.edge_type == "mention":
            node = day_graph.nodes.get(edge.head_id)
            graph.add_mention(
                edge.head_id,
                node.name if node else edge.head_id,
                edge.tail_id,
                day=day,
                kind=node.kind if node else "company",
            )
        elif edge.edge_type == "cooccur":
            left = day_graph.nodes.get(edge.head_id)
            right = day_graph.nodes.get(edge.tail_id)
            graph.add_cooccur(
                edge.head_id,
                left.name if left else edge.head_id,
                edge.tail_id,
                right.name if right else edge.tail_id,
                day=day,
            )
        elif edge.edge_type == "relation":
            head = day_graph.nodes.get(edge.head_id)
            tail = day_graph.nodes.get(edge.tail_id)
            graph.add_relation(
                edge.head_id,
                head.name if head else edge.head_id,
                edge.tail_id,
                tail.name if tail else edge.tail_id,
                edge.relation,
                day=day,
            )


def funnel_survivors(events: list[Event], config: RecommendConfig, day: str) -> list[Event]:
    """A 的召回 + 粗排，返回粗排幸存者（两套方案共用同一批候选）。"""
    reference = reference_time_for_day(day)
    recalled = recall_events(events, config.recall, reference_time=reference)
    coarse = coarse_rank(recalled, config.coarse, reference_time=reference)
    return [candidate.event for candidate in coarse.candidates]


def build_llm_judge(base: str, model: str, api_key_env: str = "", timeout: float = 600.0) -> Any:
    """构造生产口径的 Stage 3 rubric judge（官方 MiniMax，`MINIMAX_API_KEY`）。"""
    import httpx

    from ai_news_podcast.business.pipeline.v3_runner_service import make_llm_judge

    key = os.environ.get(api_key_env) if api_key_env else ""
    headers = {"Authorization": f"Bearer {key}"} if key else {}

    def _call(prompt: str) -> str:
        response = httpx.post(
            f"{base.rstrip('/')}/chat/completions",
            headers=headers,
            json={
                "model": model,
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": 24576,
                "temperature": 0.1,
            },
            timeout=timeout,
        )
        response.raise_for_status()
        return response.json()["choices"][0]["message"].get("content") or ""

    return make_llm_judge(_call)


def run_methods(
    day: str,
    events: list[Event],
    graph: KnowledgeGraph,
    *,
    config: RecommendConfig,
    keywords: list[str],
    with_full: bool,
    with_b_recall: bool,
    judge_base: str,
    judge_model: str,
    judge_key_env: str,
) -> dict[str, list[dict[str, Any]]]:
    """跑一天的四/三种方法，返回 {method: [{event_id, title, rank}]}。"""
    out: dict[str, list[dict[str, Any]]] = {}
    by_id = {event.event_id: event for event in events}
    reference = reference_time_for_day(day)

    def rows(entries: list[Any]) -> list[dict[str, Any]]:
        result = []
        for entry in entries[:TOP]:
            event = by_id.get(entry.event_id)
            result.append(
                {
                    "rank": len(result) + 1,
                    "event_id": entry.event_id,
                    "title": event.representative_title if event else "",
                    "score": round(float(entry.score), 6),
                }
            )
        return result

    out["a_rules"] = rows(
        recommend(
            events, config_path=ROOT / "config" / "recommend_v3.yaml", reference_time=reference
        )
    )
    if with_full:
        a_judge = build_llm_judge(judge_base, judge_model, judge_key_env)
        a_judged: dict[str, dict[str, Any]] = {}

        def _track_a(batch: list[Event]) -> dict[str, dict[str, Any]]:
            got = a_judge(batch) or {}
            a_judged.update(got)
            return got

        out["a_full"] = rows(
            recommend(
                events,
                config_path=ROOT / "config" / "recommend_v3.yaml",
                reference_time=reference,
                llm_judge=_track_a,
            )
        )
        # LLM 判到的条数：<候选数说明调用被截断/超时后静默降级，用来判断这天算不算有效。
        out["_llm_judged_a_full"] = len(a_judged)

    # B 全池：当前生产 graph 模式的做法
    b_pool = recommend_with_graph(
        events, graph, limit=TOP, ai_text_keywords=tuple(keywords), reference_time=reference
    )
    out["b_pool"] = rows(b_pool.shortlist)

    # B 走 A 的漏斗：同一批 20 个候选，只把精排换成图谱分
    survivors = funnel_survivors(events, config, day)
    b_funnel = recommend_with_graph(
        survivors, graph, limit=TOP, ai_text_keywords=tuple(keywords), reference_time=reference
    )
    out["b_funnel"] = rows(b_funnel.shortlist)
    out["_funnel_candidates"] = [
        {"event_id": event.event_id, "title": event.representative_title} for event in survivors
    ]

    # B 当「第 7 路召回」：A 的粗排候选 ∪ B 的 top15，再走一次 A 的精排+重排。
    # 这才是「图只补候选、排序仍交给 A」的落地形态，用来验证 B 的增量能否被 A 的排序器吃到。
    if with_b_recall:
        pool = list(survivors)
        seen = {event.event_id for event in pool}
        for entry in b_pool.shortlist:
            event = by_id.get(entry.event_id)
            if event is not None and event.event_id not in seen:
                pool.append(event)
                seen.add(event.event_id)
        # 关键：这里只走 A 的精排 + 重排，**不再过 A 的召回/粗排门槛**，
        # 否则 B 的候选会被 A 的准入闸门直接筛掉，测出来永远是「加了等于没加」。
        scored = score_events(pool, config.fine)
        if with_full:
            # 候选池 32 条 > llm_top_k=20，必须整池判分；否则未被判分的条目停在纯规则基线，
            # 会出现「没被 LLM 看过反而占便宜」的排序错位（见 service._apply_llm_judge 注释）。
            from dataclasses import replace as dc_replace

            from ai_news_podcast.business.recommend.service import _apply_llm_judge

            full_cfg = dc_replace(config, fine=dc_replace(config.fine, llm_top_k=len(pool)))
            judge = build_llm_judge(judge_base, judge_model, judge_key_env)
            b_judged: dict[str, dict[str, Any]] = {}

            def _chunked(batch: list[Event]) -> dict[str, dict[str, Any]]:
                # 32~35 条一次性 rubric 调用会超 600s/被截断（2026-12-07 实测），
                # 分块 12 条一批，逐批判分后合并。
                merged: dict[str, dict[str, Any]] = {}
                for start in range(0, len(batch), 12):
                    got = judge(batch[start : start + 12]) or {}
                    merged.update(got)
                b_judged.update(merged)
                return merged

            scored = _apply_llm_judge(scored, _chunked, full_cfg)
            out["_llm_judged_a_plus_b"] = len(b_judged)
        reranked = rerank(scored, config.rerank, reference_time=reference)
        out["a_plus_b"] = [
            {
                "rank": index + 1,
                "event_id": item.event.event_id,
                "title": item.event.representative_title,
                "score": round(float(item.final_score), 6),
            }
            for index, item in enumerate(reranked[:TOP])
        ]
        out["_union_pool_size"] = len(pool)
    return out


def load_gold(paths: list[Path]) -> dict[str, bool]:
    gold: dict[str, bool] = {}
    for path in paths:
        if not path.is_file():
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("worth_publishing") is None:
                continue
            event_id = str(row.get("event_id") or "")
            if not event_id:
                continue
            # 多个判分模型取多数票；无法投票（1 个）时取该判定
            gold.setdefault(event_id, [])
            gold[event_id].append(bool(row["worth_publishing"]))
    return {key: sum(values) * 2 > len(values) for key, values in gold.items()}


def summarize(
    results: dict[str, dict[str, list[dict[str, Any]]]],
    gold: dict[str, bool],
    days: list[str],
) -> dict[str, Any]:
    summary: dict[str, Any] = {"days": days, "gold_positive": sum(gold.values()), "methods": {}}
    methods = [
        method
        for method in ("a_rules", "a_full", "a_plus_b", "b_pool", "b_funnel")
        if any(method in day_rows for day_rows in results.values())
    ]
    for method in methods:
        picked = 0
        positive = 0
        unlabeled = 0
        by_day: dict[str, int] = {}
        picked_ids: set[str] = set()
        for day in days:
            hits = 0
            for row in results.get(day, {}).get(method, []):
                picked += 1
                picked_ids.add(row["event_id"])
                verdict = gold.get(row["event_id"])
                if verdict is None:
                    unlabeled += 1
                    continue
                if verdict:
                    hits += 1
                    positive += 1
            by_day[day] = hits
        judged = picked - unlabeled
        summary["methods"][method] = {
            "picked": picked,
            "judged": judged,
            "unlabeled": unlabeled,
            "positive": positive,
            "p_at_15": round(positive / max(1, judged), 3),
            "by_day": by_day,
            "ids": sorted(picked_ids),
        }
    return summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", nargs="+", required=True)
    ap.add_argument(
        "--gold",
        nargs="+",
        default=[
            "data/eval/pool_gold/labels_j1_deepseek.jsonl",
            "data/eval/pool_gold/labels_j2_gemini.jsonl",
        ],
    )
    ap.add_argument("--out", default="data/eval/pool_gold/ab_pool.json")
    ap.add_argument("--with-full", action="store_true", help="额外跑 A 方案 + LLM 精排（生产口径）")
    ap.add_argument(
        "--with-b-recall",
        action="store_true",
        help="额外跑「A 粗排候选 ∪ B top15 再走 A 精排」（图当第 7 路召回）",
    )
    ap.add_argument(
        "--graph-file", default="", help="用预建图谱（spaCy 事件图），空=用 Stage-2 标注图"
    )
    ap.add_argument("--judge-base", default="https://api.minimaxi.com/v1")
    ap.add_argument("--judge-model", default="MiniMax-M3.1-Flash")
    ap.add_argument("--judge-key-env", default="MINIMAX_API_KEY")
    args = ap.parse_args(argv)

    config = RecommendConfig.load(ROOT / "config" / "recommend_v3.yaml")
    keywords = list(config.recall.ai_text_keywords)
    gold = load_gold([ROOT / path for path in args.gold])
    print(f"池子金标：{len(gold)} 条事件，其中 worth=true {sum(gold.values())} 条")

    graph = load_graph_file(ROOT / args.graph_file) if args.graph_file else KnowledgeGraph()
    warmup_days = sorted(
        path.name for path in OCEAN.glob("*") if path.is_dir() and path.name >= GRAPH_WARMUP_START
    )
    days = [day for day in args.days if day in warmup_days]
    if not days:
        raise SystemExit("没有可用的日期")
    last_day = max(days)

    results: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(dict)
    for day in warmup_days:
        events = load_events(day)
        if not args.graph_file:
            merge_into_graph(graph, events, day)
        if day > last_day:
            break
        if day not in days:
            continue
        if day == last_day or day in days:
            with_full = args.with_full
            with_b_recall = args.with_b_recall
            results[day] = run_methods(
                day,
                events,
                graph,
                config=config,
                keywords=keywords,
                with_full=with_full,
                with_b_recall=with_b_recall,
                judge_base=args.judge_base,
                judge_model=args.judge_model,
                judge_key_env=args.judge_key_env,
            )
        print(f"{day}: {len(events)} 事件已跑", flush=True)

    summary = summarize(results, gold, days)
    summary["graph"] = {"nodes": len(graph.nodes), "edges": len(graph.edges)}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps({"summary": summary, "results": results}, ensure_ascii=False, indent=1),
        encoding="utf-8",
    )
    print("\n方法          P@15   正例/已判   未标")
    for method, row in summary["methods"].items():
        print(
            f"{method:<12} {row['p_at_15']:<7} {row['positive']}/{row['judged']:<8} {row['unlabeled']}"
        )
    print(f"\n图：节点 {len(graph.nodes)}，边 {len(graph.edges)}")
    print(f"已写 {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
