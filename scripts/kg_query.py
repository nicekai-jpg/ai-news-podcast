#!/usr/bin/env python3
"""知识图谱查询 CLI：build / entity。

用法：
    python scripts/kg_query.py build --date 2026-11-25
    python scripts/kg_query.py entity openai
    python scripts/kg_query.py entity openai --since 2026-11-20 --json
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ai_news_podcast.business.kg.entity_relations import (  # noqa: E402
    extract_relations,
    load_company_parser,
)
from ai_news_podcast.business.kg.knowledge_graph import (  # noqa: E402
    EDGE_RELATION,
    build_day_graph,
    edge_status,
    load_graph,
    merge_day_graph,
)
from ai_news_podcast.business.kg.lexicon import KGlexicon  # noqa: E402


def _load_day(date_str: str, data_dir: Path) -> tuple[list[dict], list[dict]]:
    ocean = data_dir / "ocean" / date_str
    items = json.loads((ocean / "items.json").read_text(encoding="utf-8"))
    events = json.loads((ocean / "events.json").read_text(encoding="utf-8"))
    return items, events


def cmd_build(args: argparse.Namespace) -> int:
    data_dir = Path(args.data_dir)
    items, events = _load_day(args.date, data_dir)
    lexicon = KGlexicon.load()
    parser = load_company_parser(lexicon)
    rows = extract_relations(items, lexicon=lexicon, parser=parser).relations
    day_graph = build_day_graph(events, relations=[row.to_dict() for row in rows], day=args.date)
    stats = merge_day_graph(data_dir, day_graph, keep_days=args.keep_days, today=args.date)
    print(
        f"{args.date}: 关系边 {len(rows)} 条 → 当日图 {len(day_graph.edges)} 边；"
        f"库内 {stats['nodes']} 节点 / {stats['edges']} 边"
    )
    return 0


def cmd_entity(args: argparse.Namespace) -> int:
    graph = load_graph(Path(args.data_dir))
    rows = graph.edges_for_entity(args.entity, edge_types=(EDGE_RELATION,), since=args.since)
    if not rows:
        print(f"{args.entity}: 没有关系边")
        return 0
    if args.json:
        print(json.dumps([edge.to_dict() for edge in rows], ensure_ascii=False, indent=2))
        return 0
    names = {node.node_id: node.name for node in graph.nodes.values()}
    print(f"{args.entity}（{names.get(args.entity, args.entity)}）：{len(rows)} 条关系边")
    for edge in rows:
        other = edge.tail_id if edge.head_id == args.entity else edge.head_id
        direction = "→" if edge.head_id == args.entity else "←"
        status = edge_status(edge, today=args.today, max_age_days=args.max_age)
        print(
            f"  {direction} {edge.relation:<12s} {other:<12s} "
            f"首见 {edge.first_seen or edge.day or '?'}  "
            f"印证 {edge.count} 次  {status:<8s} {edge.evidence[:36]}"
        )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="知识图谱查询（关系边）")
    parser.add_argument("--data-dir", default="data")
    sub = parser.add_subparsers(dest="cmd", required=True)

    build = sub.add_parser("build", help="把某天的关系边并进图库")
    build.add_argument("--date", required=True)
    build.add_argument("--keep-days", type=int, default=90)
    build.set_defaults(func=cmd_build)

    entity = sub.add_parser("entity", help="查一个实体的关系边")
    entity.add_argument("entity")
    entity.add_argument("--since", default="")
    entity.add_argument("--today", default="")
    entity.add_argument("--max-age", type=int, default=7)
    entity.add_argument("--json", action="store_true")
    entity.set_defaults(func=cmd_entity)

    args = parser.parse_args()
    if getattr(args, "today", "") == "":
        args.today = date.today().isoformat()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
