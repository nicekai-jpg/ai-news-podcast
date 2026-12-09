#!/usr/bin/env python3
"""用 spaCy + 注入词表抽三元组，建「事件级」知识图谱，供 S3 方案 B 对比用。

为什么要单独建：生产图谱（`build_day_graph`）只用 Stage-2 的 `labels.subjects`，
实体是受控词表（17 天也就 90 多个节点）——新公司、新产品名进不去图。
上一轮实验里「spaCy + 注入词表」是 NLP 图谱里最好的一档，但那是**文章级**伪事件；
这里把它落到**事件级**：每篇文章的三元组归到它当天所属的事件上。

关键约定：**按天处理、不跨天去重**。同一篇文章会在连续几天的 72h 窗口里重复出现，
但它的 event_id 每天不同；跨天去重会让 11-20 的事件拿不到它自己的提及边。

产物：`data/eval/pool_gold/graph_spacy_event.json`（节点/边，带 day，
可被 `s3_pool_ab_eval.py --graph-file` 直接读）。

用法：
    uv run python scripts/build_spacy_event_graph.py \
        --days 2026-11-17 ... 2026-11-23 \
        --vocab data/nlp_exp/out/vocab.json \
        --out data/eval/pool_gold/graph_spacy_event.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from kg_graph_matrix import extended_nlp_dir, triples_rules  # noqa: E402

from ai_news_podcast.business.kg.knowledge_graph import KnowledgeGraph  # noqa: E402

OCEAN = ROOT / "data" / "ocean"


def node_id(name: str) -> str:
    return "open:" + "".join(name.split()).lower()


def day_articles(day: str) -> list[dict]:
    """当天 items.json 的文章（保留 event_id 的当日归属）。"""
    path = OCEAN / day / "items.json"
    if not path.is_file():
        return []
    arts = []
    for item in json.loads(path.read_text(encoding="utf-8")):
        item_id = str(item.get("item_id") or "")
        event_id = str(item.get("event_id") or "")
        text = str(item.get("full_text") or item.get("summary") or "")
        if not item_id or not event_id or not text:
            continue
        arts.append(
            {
                "item_id": item_id,
                "event_id": event_id,
                "day": day,
                "title": str(item.get("title") or ""),
                "summary": str(item.get("summary") or ""),
                "text": text,
                "link": str(item.get("link") or ""),
                "lang": str(item.get("lang") or "zh"),
            }
        )
    return arts


def add_event_triples(
    graph: KnowledgeGraph,
    arts: list[dict],
    triples: dict[str, list[tuple[str, str, str]]],
    day: str,
) -> int:
    event_of = {art["item_id"]: art["event_id"] for art in arts}
    covered = 0
    for item_id, rows in triples.items():
        event_id = event_of.get(item_id)
        if not event_id or not rows:
            continue
        entities: set[tuple[str, str]] = set()
        for subject, predicate, obj in rows:
            if not subject:
                continue
            entities.add((node_id(subject), subject))
            graph.add_mention(node_id(subject), subject, event_id, day=day)
            if obj:
                entities.add((node_id(obj), obj))
                graph.add_mention(node_id(obj), obj, event_id, day=day)
                graph.add_relation(
                    node_id(subject), subject, node_id(obj), obj, predicate or "其他", day=day
                )
        unique = sorted(entities)
        for index, (left_id, left_name) in enumerate(unique):
            for right_id, right_name in unique[index + 1 :]:
                graph.add_cooccur(left_id, left_name, right_id, right_name, day=day)
        covered += 1
    return covered


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", nargs="+", required=True)
    ap.add_argument("--vocab", default="data/nlp_exp/out/vocab.json")
    ap.add_argument("--out", default="data/eval/pool_gold/graph_spacy_event.json")
    args = ap.parse_args(argv)

    nlp_dir = extended_nlp_dir(ROOT / args.vocab)
    graph = KnowledgeGraph()
    stats: dict[str, int] = {}
    started = time.monotonic()
    for day in sorted(args.days):
        day_started = time.monotonic()
        arts = day_articles(day)
        if not arts:
            print(f"{day}: 没有文章，跳过")
            continue
        triples = triples_rules(arts, "spacy", nlp_dir)
        covered = add_event_triples(graph, arts, triples, day)
        articles_with = sum(1 for art in arts if triples.get(art["item_id"]))
        stats[day] = articles_with
        print(
            f"{day}: 文章 {len(arts)}，有三元组 {articles_with}，"
            f"覆盖事件 {covered}（{time.monotonic() - day_started:.0f}s）",
            flush=True,
        )

    payload = {
        "nodes": graph.to_nodes_payload(),
        "edges": graph.to_edges_payload(),
        "stats": stats,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    print(
        f"图谱：节点 {len(graph.nodes)}，边 {len(graph.edges)}"
        f"（{time.monotonic() - started:.0f}s）→ {out}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
