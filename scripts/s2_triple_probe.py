#!/usr/bin/env python3
"""S2 三元组方案（方案 B）的第一步测量：只统计，不改生产代码、不写生产数据。

对应 ``docs/s2_triple_pipeline.md`` 第 9 节，测三件事：

1. 条目覆盖率  至少抽到 1 条 A 档三元组的条目 ÷ 全部条目
2. 主干是否对  按 3.6 的三关过滤，看每篇能否挑出主干（人工抽检用导出文件）
3. 拆碎程度    拿 A 方案已聚好的事件，看 B 方案把它们拆成几组

用法：
    uv run python scripts/s2_triple_probe.py --date 2026-11-25
    uv run python scripts/s2_triple_probe.py --date 2026-11-25 --limit 100 --out-md /tmp/b.md

读：``data/ocean/{date}/items.json`` + ``events.json``（已有产物，不重新抓取）
写：``data/probe/s2_triple/{date}/``（新目录，不碰 data/facts 与 data/ocean）

口径说明（和设计文档的差别，这里如实标出来）：

- 设计里 B1 是「按条目抽」，这里**复用现有按事件抽的实现** ``build_facts``，只取它按条目
  归拢后的结果。两者差异在于 ``MAX_SOURCES_PER_EVENT`` 会截断同一事件的多来源条目，
  所以本脚本报的「条目覆盖率」是**保守估计**——被截断的条目没有机会抽三元组。
- 主干过滤（3.6）的三关里，第一关（句子过滤）已由 ``build_facts`` 内部分句完成；
  这里实现第二关（主语必须像主体）和第三关（打分取 Top 2-3）。
- 设计里 3.5 修订为「宾语不要求进词表」。现有 ``grade`` 的 A 档判定里，
  ``object_weak``（宾语不在词表）会把人降到 B——这正好能测出「要求宾语进词表」会损失多少。
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ai_news_podcast.business.contracts import Event  # noqa: E402
from ai_news_podcast.business.kg.lexicon import KGlexicon  # noqa: E402
from ai_news_podcast.business.kg.noise import pick_article_subject  # noqa: E402
from ai_news_podcast.business.kg.service import build_facts  # noqa: E402
from ai_news_podcast.business.kg.types import FactCard  # noqa: E402
from ai_news_podcast.business.pipeline.kg_stage_service import (  # noqa: E402
    load_facts_config,
)

# 3.6 第三关：谓词里「更像新闻」的动作类别（canonical relation）
NEWSY_RELATIONS = {
    "release",
    "open_source",
    "update",
    "pricing",
    "supply",
    "deploy",
    "funding",
    "acquisition",
    "partnership",
    "benchmark",
    "personnel",
    "layoff",
    "regulation",
    "legal",
    "incident",
}
TOP_K = 3


def _reason_stats(cards: list[FactCard]) -> tuple[Counter, int, list[FactCard], list[FactCard]]:
    """B 档的理由分布。

    A 档为 0 时，光看档位说明不了问题——可能是判档太严，也可能是抽得烂。
    这两个分支在这里分开统计，报告里能直接看出来。
    """
    reason_counts: Counter = Counter()
    subject_open_only = 0
    for card in cards:
        reasons = set(card.grade_reasons or ())
        for reason in reasons:
            reason_counts[reason] += 1
        if reasons <= {"subject_open"}:
            subject_open_only += 1
    object_weak = [c for c in cards if "object_weak" in (c.grade_reasons or ())]
    object_weak_only = [
        c
        for c in object_weak
        if set(c.grade_reasons or ()) <= {"object_weak", "object_weak_unknown"}
    ]
    return reason_counts, subject_open_only, object_weak, object_weak_only


def _load_day(date_str: str, data_dir: Path) -> tuple[list[dict], list[Event]]:
    ocean = data_dir / "ocean" / date_str
    if not ocean.is_dir():
        raise SystemExit(f"找不到 {ocean}，先确认该日期已有 Stage 2 产物")
    items = json.loads((ocean / "items.json").read_text(encoding="utf-8"))
    events = [
        Event.from_dict(row)
        for row in json.loads((ocean / "events.json").read_text(encoding="utf-8"))
    ]
    return items, events


def _triple_key(card: FactCard) -> tuple[str, str, str]:
    subject = str(card.subject.get("id") or card.subject.get("name") or "")
    obj = ""
    for name in ("object", "person", "role"):
        slot = card.slots.get(name) or {}
        text = str(slot.get("text") or "")
        if text:
            obj = text
            break
    return (subject, card.relation, obj)


def _article_subject_text(title: str, lexicon: KGlexicon) -> str:
    value = pick_article_subject(title, lexicon)
    return value.text if value is not None else ""


def _position_score(card: FactCard, title: str, subject_freq: Counter) -> float:
    """3.6 第三关的主干分（全部是规则，权重按设计初值）。

    ``title`` 必须是**这张卡自己所属条目**的标题。早先版本传的是同事件所有条目的
    标题列表，等于「只要事件里有人提过就算标题命中」，主干分被稀释、Top K 挑出来的
    也不是这篇文章的主干。
    """
    score = 0.0
    sentence = str(card.evidence.get("sentence") or "")
    object_slot = card.slots.get("object") or {}
    object_text = str(object_slot.get("text") or "")
    subject_text = str(card.subject.get("name") or "")

    # 出现在标题里：最高权重（主语或宾语命中本条目的标题）
    title_hit = bool(
        title and (subject_text in title or (object_text and object_text in title))
    )
    if title_hit:
        score += 10.0
    # 谓词是新闻动作
    if card.relation in NEWSY_RELATIONS:
        score += 3.0
    # 主语出现次数
    score += min(subject_freq.get(subject_text, 0), 10) * 0.2
    # 宾语是词表里的具体对象
    if str(object_slot.get("entity_id") or ""):
        score += 1.0
    # 句子太短扣分
    if len(sentence) < 10:
        score -= 1.0
    return round(score, 2)


def _scope(
    items: list[dict], events: list[Event], usable: list[dict], limit: int
) -> tuple[list[dict], list[Event]]:
    """``--limit`` 只用于调试：把条目和事件都裁到前 N 条去重后的条目。"""
    if not limit:
        return items, events
    usable_ids = {str(row.get("item_id")) for row in usable[:limit]}
    scoped_items = [row for row in items if str(row.get("item_id")) in usable_ids]
    scoped_events: list[Event] = []
    for event in events:
        kept = [i for i in event.item_ids if i in usable_ids]
        if not kept:
            continue
        scoped_events.append(
            Event.from_dict({**event.to_dict(), "item_ids": kept}) if event.item_ids else event
        )
    return scoped_items, scoped_events


def measure(date_str: str, data_dir: Path, config_dir: Path, limit: int) -> dict[str, object]:
    items, events = _load_day(date_str, data_dir)
    lexicon = KGlexicon.load(config_dir / "nlp")
    cfg = load_facts_config(config_dir)

    usable = [row for row in items if not str(row.get("dup_of") or "")]
    total_items = len(items)
    dedup_items = len(usable)
    items_for_run, events_for_run = _scope(items, events, usable, limit)

    result = build_facts(
        items_for_run,
        events_for_run,
        date_str=date_str,
        config=cfg,
        lexicon=lexicon,
    )

    cards_by_item: dict[str, list[FactCard]] = defaultdict(list)
    for card in result.cards:
        cards_by_item[str(card.evidence.get("item_id") or "")].append(card)

    scope_ids = {str(row.get("item_id")) for row in items_for_run}
    scope_ids |= {str(c.get("item_id") or "") for c in result.c_samples if c.get("item_id")}
    candidate_items = {i for i in scope_ids if i}

    grade_counts = Counter(card.grade for card in result.cards)
    items_with_a = {i for i, cards in cards_by_item.items() if any(c.grade == "A" for c in cards)}
    items_with_any = {i for i, cards in cards_by_item.items() if cards}

    reason_counts, subject_open_only_b, object_weak_cards, object_weak_only_b = _reason_stats(
        result.cards
    )

    # ---- 第二、三关：主干 ----
    titles_by_item = {str(row.get("item_id")): str(row.get("title") or "") for row in items_for_run}
    a_items = sorted(items_with_a)
    trunk_rows: list[dict[str, object]] = []
    items_with_trunk = 0
    for item_id in a_items:
        cards = [c for c in cards_by_item[item_id] if c.grade == "A"]
        title = titles_by_item.get(item_id, "")
        article_subject = _article_subject_text(title, lexicon)
        subject_freq = Counter(str(c.subject.get("name") or "") for c in cards)
        kept = []
        for card in cards:
            if not str(card.subject.get("id") or ""):
                continue  # 第二关：主语必须在词表里（卡片字段名是 id，不是 entity_id）
            kept.append(card)
        picked = sorted(
            kept,
            key=lambda c: -_position_score(c, title, subject_freq),
        )[:TOP_K]
        if picked:
            items_with_trunk += 1
        trunk_rows.append(
            {
                "item_id": item_id,
                "title": title,
                "article_subject": article_subject,
                "a_cards": len(cards),
                "passed_gate2": len(kept),
                "trunk": [
                    {
                        "subject": c.subject.get("name"),
                        "subject_in_lexicon": bool(c.subject.get("id")),
                        "relation": c.relation,
                        "object": (c.slots.get("object") or {}).get("text"),
                        "sentence": (c.evidence.get("sentence") or "")[:80],
                        "score": _position_score(c, title, subject_freq),
                    }
                    for c in picked
                ],
            }
        )

    # ---- 拆碎程度：A 方案事件 → B 方案三元组键 ----
    split_rows: list[dict[str, object]] = []
    for event in events_for_run:
        member_ids = [i for i in event.item_ids if i in cards_by_item]
        if len(event.item_ids) < 2 or not member_ids:
            continue
        keys: set[tuple[str, str, str]] = set()
        for item_id in member_ids:
            for card in cards_by_item[item_id]:
                if card.grade == "A":
                    keys.add(_triple_key(card))
        if not keys:
            continue
        # 同一事件里，三元组键按「主语+关系」粗聚，算有几个不同事件
        coarse = {(k[0], k[1]) for k in keys}
        split_rows.append(
            {
                "event_id": event.event_id,
                "title": event.representative_title,
                "items": len(event.item_ids),
                "items_with_a": len(member_ids),
                "triple_keys": len(keys),
                "coarse_groups": len(coarse),
            }
        )

    summary = {
        "date": date_str,
        "config_dir": str(config_dir),
        "limit": limit,
        "items": {
            "total": total_items,
            "after_dedup": dedup_items,
            "in_scope": len(candidate_items),
            "with_any_card": len(items_with_any),
            "with_a_card": len(items_with_a),
            "coverage_any": round(len(items_with_any) / max(len(candidate_items), 1), 4),
            "coverage_a": round(len(items_with_a) / max(len(candidate_items), 1), 4),
        },
        "cards": {
            "total": len(result.cards),
            "by_grade": dict(grade_counts),
            "reason_counts": dict(reason_counts.most_common()),
            "subject_open_only_b": subject_open_only_b,
            "object_weak_cards": len(object_weak_cards),
            "object_weak_only_b": len(object_weak_only_b),
        },
        "stats": {
            "sentences": result.stats.sentences,
            "clauses": result.stats.clauses,
            "predicates": result.stats.predicates,
            "candidates": result.stats.candidates,
            "errors": result.stats.errors,
            "truncated": result.truncated,
        },
        "trunk": {
            "items_with_a": len(a_items),
            "items_with_trunk": items_with_trunk,
            "trunk_rate": round(items_with_trunk / max(len(a_items), 1), 4),
        },
        "split": {
            "events_examined": len(split_rows),
            "mean_coarse_groups": round(
                sum(r["coarse_groups"] for r in split_rows) / max(len(split_rows), 1), 3
            ),
            "events_split": sum(1 for r in split_rows if r["coarse_groups"] > 1),
        },
    }
    return {
        "summary": summary,
        "trunk_rows": trunk_rows,
        "split_rows": split_rows,
        "c_samples": result.c_samples[:50],
        "unmatched_subjects": result.stats.unmatched_subjects[:20],
        "unmatched_verbs": result.stats.unmatched_verbs[:20],
    }


def _render_md(payload: dict[str, object]) -> str:
    s = payload["summary"]  # type: ignore[index]
    items = s["items"]  # type: ignore[index]
    cards = s["cards"]  # type: ignore[index]
    trunk = s["trunk"]  # type: ignore[index]
    split = s["split"]  # type: ignore[index]
    stats = s["stats"]  # type: ignore[index]
    lines = [
        f"# S2 三元组方案 测量报告 · {s['date']}",  # type: ignore[index]
        "",
        "> 本报告由 `scripts/s2_triple_probe.py` 生成，只读已有 Stage 2 产物，不写生产数据。",
        "",
        "## 1 条目覆盖率",
        "",
        "| 指标 | 数值 |",
        "|---|---|",
        f"| 条目总数 | {items['total']} |",  # type: ignore[index]
        f"| 去重后 | {items['after_dedup']} |",  # type: ignore[index]
        f"| 参与抽取 | {items['in_scope']} |",  # type: ignore[index]
        f"| 至少 1 张卡 | {items['with_any_card']} |",  # type: ignore[index]
        f"| 至少 1 张 A 档 | {items['with_a_card']} |",  # type: ignore[index]
        f"| **覆盖率（任意档）** | **{items['coverage_any']:.1%}** |",  # type: ignore[index]
        f"| **覆盖率（A 档）** | **{items['coverage_a']:.1%}** |",  # type: ignore[index]
        "",
        "## 2 卡片判档",
        "",
        "| 档 | 数量 |",
        "|---|---|",
    ]
    for grade, count in sorted(cards["by_grade"].items()):  # type: ignore[index]
        lines.append(f"| {grade} | {count} |")
    lines += [
        f"| 合计 | {cards['total']} |",  # type: ignore[index]
        "",
        "### 为什么落 B（理由出现次数，一张卡可能命中多个）",
        "",
        "| 理由 | 次数 |",
        "|---|---|",
    ]
    for reason, count in (cards.get("reason_counts") or {}).items():  # type: ignore[index]
        lines.append(f"| {reason} | {count} |")
    lines += [
        "",
        f"其中**只差 `subject_open`**（主语不在词表、其余都对）的卡：**{cards.get('subject_open_only_b', 0)}** 张。",  # type: ignore[index]
        f"`object_weak`（宾语不在词表）的卡：**{cards['object_weak_cards']}** 张，"  # type: ignore[index]
        f"其中仅因宾语弱而落 B 的：**{cards['object_weak_only_b']}** 张。",  # type: ignore[index]
        "",
        "## 3 主干命中",
        "",
        "| 指标 | 数值 |",
        "|---|---|",
        f"| 有 A 档卡的条目 | {trunk['items_with_a']} |",  # type: ignore[index]
        f"| 能挑出主干 | {trunk['items_with_trunk']} |",  # type: ignore[index]
        f"| **主干命中率** | **{trunk['trunk_rate']:.1%}** |",  # type: ignore[index]
        "",
        "## 4 拆碎程度",
        "",
        "| 指标 | 数值 |",
        "|---|---|",
        f"| 参与统计的 A 方案事件 | {split['events_examined']} |",  # type: ignore[index]
        f"| 平均被拆成几组 | {split['mean_coarse_groups']} |",  # type: ignore[index]
        f"| 被拆开的事件数 | {split['events_split']} |",  # type: ignore[index]
        "",
        "## 5 解析统计",
        "",
        "| 项 | 数值 |",
        "|---|---|",
        f"| 句 | {stats['sentences']} |",  # type: ignore[index]
        f"| 子句 | {stats['clauses']} |",  # type: ignore[index]
        f"| 谓词 | {stats['predicates']} |",  # type: ignore[index]
        f"| 候选 | {stats['candidates']} |",  # type: ignore[index]
        f"| 错误 | {stats['errors']} |",  # type: ignore[index]
        f"| 是否被 max_seconds 截断 | {stats['truncated']} |",  # type: ignore[index]
        "",
        "## 6 下一步",
        "",
        "按 `docs/s2_triple_pipeline.md` §9 的判定线逐条对照上面四个数字，",
        "然后把 `trunk_sample.jsonl` 人工看一遍，确认主干三元组是不是这文章真正在讲的事。",
        "",
    ]
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--date", required=True, help="YYYY-MM-DD，需已有 data/ocean 产物")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--config-dir", default="config")
    parser.add_argument("--limit", type=int, default=0, help="只跑前 N 条（调试用，0=全量）")
    parser.add_argument("--out-dir", default="", help="默认 data/probe/s2_triple/{date}")
    args = parser.parse_args()

    out_dir = Path(args.out_dir) if args.out_dir else ROOT / "data/probe/s2_triple" / args.date
    payload = measure(args.date, Path(args.data_dir), Path(args.config_dir), args.limit)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.json").write_text(
        json.dumps(payload["summary"], ensure_ascii=False, indent=2), encoding="utf-8"
    )
    with (out_dir / "trunk_sample.jsonl").open("w", encoding="utf-8") as fh:
        for row in payload["trunk_rows"]:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    with (out_dir / "split_sample.jsonl").open("w", encoding="utf-8") as fh:
        for row in payload["split_rows"]:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    with (out_dir / "c_samples.jsonl").open("w", encoding="utf-8") as fh:
        for row in payload["c_samples"]:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    md = _render_md(payload)
    (out_dir / "report.md").write_text(md, encoding="utf-8")
    print(md)
    print(f"\n产物：{out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
