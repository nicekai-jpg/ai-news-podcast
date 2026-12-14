#!/usr/bin/env python3
"""事件框架抽取 CLI（LLM 路线，实验用）：build / report / compare。

和 `kg_facts.py`（零 LLM 规则层）并列，不接入流水线；用于回答一个问题：
在**同一天、同一批事件**上，LLM 事件框架能不能把 A 档覆盖率从个位数拉起来。

用法：
    python scripts/kg_frames.py build --date 2026-11-25 --limit 15
    python scripts/kg_frames.py build --date 2026-11-25 --limit 3 --dry-run
    python scripts/kg_frames.py report --date 2026-11-25
    python scripts/kg_frames.py compare --date 2026-11-25
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import yaml  # noqa: E402

from ai_news_podcast.business.kg.frames import (  # noqa: E402
    FrameClaim,
    build_prompt,
    extract_event_frames,
    select_top_events,
)
from ai_news_podcast.business.kg.schema import load_schemas  # noqa: E402
from ai_news_podcast.business.pipeline import llm_usage_service  # noqa: E402
from ai_news_podcast.business.pipeline.llm_client_service import call_llm  # noqa: E402


def _load_env() -> None:
    try:
        from dotenv import load_dotenv
    except ImportError:
        return
    load_dotenv(ROOT / ".env")


def _llm_cfg(config_dir: Path, stage: str) -> dict[str, Any]:
    """按 Stage 组装 call_llm 配置：base 取 config.yaml，模型/参数取 pipeline_v3.yaml。"""
    base = (yaml.safe_load((config_dir / "config.yaml").read_text(encoding="utf-8")) or {}).get(
        "llm"
    ) or {}
    v3 = (yaml.safe_load((config_dir / "pipeline_v3.yaml").read_text(encoding="utf-8")) or {}).get(
        "llm"
    ) or {}
    model = (v3.get("stage_models") or {}).get(stage) or base.get("model")
    options = dict((v3.get("stage_options") or {}).get(stage) or {})
    cfg = dict(base)
    cfg["model"] = model
    cfg.update(options)
    return cfg


def _load_day(date_str: str, data_dir: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    ocean = data_dir / "ocean" / date_str
    items = json.loads((ocean / "items.json").read_text(encoding="utf-8"))
    events = json.loads((ocean / "events.json").read_text(encoding="utf-8"))
    return items, events


def _write_outputs(
    date_str: str, data_dir: Path, claims: list[FrameClaim], manifest: dict[str, Any]
) -> Path:
    facts_dir = data_dir / "facts"
    facts_dir.mkdir(parents=True, exist_ok=True)
    jsonl = facts_dir / f"frames-{date_str}.jsonl"
    with jsonl.open("w", encoding="utf-8") as handle:
        for claim in claims:
            handle.write(json.dumps(claim.to_dict(), ensure_ascii=False) + "\n")
    (facts_dir / f"frames-manifest-{date_str}.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return jsonl


SUBJECT_TYPES = {"company", "person", "org", "product", "tech", "government"}
OBJECT_TYPES = {"company", "person", "org", "product", "tech", "government", "location"}


def _filter_claims(
    claims: list[FrameClaim], *, typed_only: bool, max_per_subject_type: int
) -> list[FrameClaim]:
    """可选的下游过滤：硬实体两端 + 同一主体同类断言限流（治「同一件事换句话抽 6 条」）。"""
    kept = claims
    if typed_only:
        kept = [
            c
            for c in kept
            if c.claim_type != "info"
            and c.subject_type in SUBJECT_TYPES
            and c.object_type in OBJECT_TYPES
        ]
    if max_per_subject_type > 0:
        counter: Counter[tuple[str, str]] = Counter()
        limited: list[FrameClaim] = []
        for claim in kept:
            key = (claim.claim_type, claim.subject_name)
            counter[key] += 1
            if counter[key] <= max_per_subject_type:
                limited.append(claim)
        kept = limited
    return kept


def cmd_build(args: argparse.Namespace) -> int:
    _load_env()
    data_dir = Path(args.data_dir)
    items, events = _load_day(args.date, data_dir)
    items_by_id = {str(row.get("item_id")): row for row in items}
    picked = select_top_events(events, limit=args.limit)
    schemas = load_schemas(Path(args.config_dir) / "nlp" / "event_schemas.yaml")
    cfg = _llm_cfg(Path(args.config_dir), args.stage)
    cfg["max_output_tokens"] = args.max_output_tokens
    cfg["timeout"] = args.timeout
    if args.dry_run:
        title = str(picked[0].get("representative_title") or "")
        from ai_news_podcast.business.kg.frames import _pick_evidence

        evidence = _pick_evidence(picked[0], items_by_id)
        print(f"事件：{title}\n证据条数：{len(evidence)}")
        print(
            build_prompt(
                title=title,
                summary=str(picked[0].get("summary") or ""),
                evidence=evidence,
                schemas=schemas,
            )[:1500]
        )
        return 0

    llm_usage_service.reset()
    started = time.time()

    def run(event: dict[str, Any]):
        return extract_event_frames(
            event,
            items_by_id,
            lambda prompt: call_llm(prompt, cfg),
            date=args.date,
            schemas=schemas,
            samples=args.samples,
        )

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(run, picked))

    claims_raw: list[FrameClaim] = [c for r in results for c in r.claims]
    claims = _filter_claims(
        claims_raw, typed_only=args.typed_only, max_per_subject_type=args.max_per_subject_type
    )
    drops: Counter[str] = Counter()
    for result in results:
        drops.update(result.drops)
    usage = llm_usage_service.snapshot()
    prompt_tokens = sum(row["prompt_tokens"] for row in usage.values())
    completion_tokens = sum(row["completion_tokens"] for row in usage.values())
    cost = round(prompt_tokens / 1e6 * 1.0 + completion_tokens / 1e6 * 4.0, 3)

    manifest = {
        "date": args.date,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "model": cfg.get("model"),
        "samples": args.samples,
        "limit": args.limit,
        "events": len(picked),
        "events_with_claims": sum(1 for r in results if r.claims),
        "claims": len(claims),
        "claims_raw": len(claims_raw),
        "filter": {
            "typed_only": args.typed_only,
            "max_per_subject_type": args.max_per_subject_type,
        },
        "claims_by_type": dict(Counter(c.claim_type for c in claims)),
        "confidence": dict(Counter(str(c.confidence) for c in claims)),
        "drops": dict(drops),
        "calls": sum(r.calls for r in results),
        "usage": usage,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "cost_cny": cost,
        "elapsed_sec": round(time.time() - started, 1),
        "event_ids": [r.event_id for r in results],
        "note": "事件选取是 Stage 3 排序的代理（AI 相关优先 + 多源 + 证据分），不是真实 shortlist",
    }
    if args.no_write:
        print(json.dumps(manifest, ensure_ascii=False, indent=2))
        return 0
    jsonl = _write_outputs(args.date, data_dir, claims, manifest)
    print(json.dumps(manifest, ensure_ascii=False, indent=2)[:2000])
    print(f"写入 {jsonl}")
    return 0


def cmd_report(args: argparse.Namespace) -> int:
    data_dir = Path(args.data_dir)
    jsonl = data_dir / "facts" / f"frames-{args.date}.jsonl"
    if not jsonl.is_file():
        print(f"没有产物：{jsonl}")
        return 2
    claims = [
        json.loads(line) for line in jsonl.read_text(encoding="utf-8").splitlines() if line.strip()
    ]
    manifest_path = jsonl.with_name(f"frames-manifest-{args.date}.json")
    manifest = (
        json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.is_file() else {}
    )
    by_event: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for claim in claims:
        by_event[claim["event_id"]].append(claim)
    print(
        f"日期 {args.date}：{len(claims)} 条断言，覆盖 {len(by_event)}/{manifest.get('events', '?')} 个事件"
    )
    print(
        f"调用 {manifest.get('calls')} 次，prompt {manifest.get('prompt_tokens')} tok / completion "
        f"{manifest.get('completion_tokens')} tok，费用约 {manifest.get('cost_cny')} 元"
    )
    print(f"丢弃原因：{manifest.get('drops')}")
    print("\n每个事件的断言数：")
    for event_id, rows in sorted(by_event.items(), key=lambda kv: -len(kv[1])):
        conf = Counter(str(r["confidence"]) for r in rows)
        print(f"  {event_id[:10]}  {len(rows)} 条  {dict(conf)}  {rows[0]['subject_name']} …")
    print("\n按类型：", dict(Counter(c["claim_type"] for c in claims)))
    return 0


def cmd_compare(args: argparse.Namespace) -> int:
    """同分母对比：同一批事件上，规则层 A/A2 与 LLM 断言的覆盖。"""
    data_dir = Path(args.data_dir)
    frames = data_dir / "facts" / f"frames-{args.date}.jsonl"
    rules = data_dir / "facts" / f"facts-{args.date}.jsonl"
    if not frames.is_file() or not rules.is_file():
        print(f"缺少产物：{frames} 或 {rules}")
        return 2
    manifest = json.loads(
        (data_dir / "facts" / f"frames-manifest-{args.date}.json").read_text(encoding="utf-8")
    )
    frame_claims = [
        json.loads(x) for x in frames.read_text(encoding="utf-8").splitlines() if x.strip()
    ]
    rule_claims = [
        json.loads(x) for x in rules.read_text(encoding="utf-8").splitlines() if x.strip()
    ]

    # 事件 → continuity_id，才能把不带 event_id 的规则卡对上
    _items, events = _load_day(args.date, data_dir)
    continuity_by_event = {
        str(e.get("event_id")): str(e.get("continuity_id") or "") for e in events
    }
    target = set(manifest.get("event_ids") or [])
    targets_cont = {continuity_by_event.get(e, "") for e in target} - {""}

    rule_a = [
        c for c in rule_claims if c.get("grade") == "A" and c.get("continuity_id") in targets_cont
    ]
    rule_a2 = [
        c for c in rule_claims if c.get("grade") == "A2" and c.get("continuity_id") in targets_cont
    ]
    llm_by_event: Counter[str] = Counter(c["event_id"] for c in frame_claims)

    print(f"同一天（{args.date}）同一批 {len(target)} 个事件：")
    print(
        f"  规则层 A 档：{len(rule_a)} 条，覆盖 {len({c['continuity_id'] for c in rule_a})} 个事件"
    )
    print(f"  规则层 A2 档：{len(rule_a2)} 条")
    print(f"  LLM 断言：{len(frame_claims)} 条，覆盖 {len(llm_by_event)} 个事件")
    full = sum(1 for v in llm_by_event.values() if v >= 3)
    print(f"  LLM 覆盖 ≥3 条的事件：{full}/{len(target)}")
    print(
        f"  规则层当天全量 A 档：{sum(1 for c in rule_claims if c.get('grade') == 'A')} 条 / "
        f"{len(rule_claims)} 条卡片"
    )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="LLM 事件框架抽取（实验）")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--config-dir", default="config")
    sub = parser.add_subparsers(dest="cmd", required=True)

    build = sub.add_parser("build", help="对 top N 事件跑抽取")
    build.add_argument("--date", required=True)
    build.add_argument("--limit", type=int, default=15)
    build.add_argument("--samples", type=int, default=2)
    build.add_argument("--workers", type=int, default=4)
    build.add_argument("--stage", default="stage2")
    build.add_argument("--typed-only", action="store_true", help="只留两端是硬实体的断言")
    build.add_argument(
        "--max-per-subject-type", type=int, default=0, help="同一事件同一主体的同类断言上限，0=不限"
    )
    build.add_argument("--max-output-tokens", type=int, default=16384)
    build.add_argument("--timeout", type=int, default=300)
    build.add_argument("--dry-run", action="store_true")
    build.add_argument("--no-write", action="store_true")
    build.set_defaults(func=cmd_build)

    report = sub.add_parser("report", help="看产物统计")
    report.add_argument("--date", required=True)
    report.set_defaults(func=cmd_report)

    compare = sub.add_parser("compare", help="与规则层同分母对比")
    compare.add_argument("--date", required=True)
    compare.set_defaults(func=cmd_compare)

    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
