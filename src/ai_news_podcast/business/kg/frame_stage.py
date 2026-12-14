"""LLM 事件框架层的编排：只对 shortlist 里的事件跑，失败不影响主链。

与 `business/kg/frames.py` 分工：那边是纯抽取（schema、引文回查、双采样），
这里负责挑事件、落盘、记统计。LLM 通过 `generate` 回调注入，避免 kg 依赖 pipeline。
"""

from __future__ import annotations

import json
import logging
import time
from collections import Counter
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ai_news_podcast.business.kg.frames import extract_event_frames
from ai_news_podcast.business.kg.schema import load_schemas

log = logging.getLogger(__name__)

Generate = Callable[[str], str | None]


@dataclass
class FramesStageStats:
    enabled: bool = True
    ok: bool = True
    events: int = 0
    events_with_claims: int = 0
    claims: int = 0
    calls: int = 0
    drops: Counter[str] = field(default_factory=Counter)
    claims_by_type: Counter[str] = field(default_factory=Counter)

    def to_dict(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "ok": self.ok,
            "events": self.events,
            "events_with_claims": self.events_with_claims,
            "claims": self.claims,
            "calls": self.calls,
            "drops": dict(self.drops),
            "claims_by_type": dict(self.claims_by_type),
        }


def run_frames_stage(
    *,
    events: list[Any],
    items: list[dict[str, Any]],
    event_ids: list[str],
    generate: Generate,
    date_str: str,
    data_root: str | Path,
    limit: int = 15,
    samples: int = 2,
    workers: int = 4,
) -> dict[str, Any]:
    """按 shortlist 顺序取前 `limit` 个事件抽框架；写 jsonl + manifest。"""
    started = time.time()
    items_by_id = {str(row.get("item_id")): row for row in items}
    event_by_id = {str(event.event_id): event for event in events}
    picked = [event_by_id[eid] for eid in event_ids if eid in event_by_id][:limit]
    schemas = load_schemas()
    stats = FramesStageStats(events=len(picked))
    claims: list[dict[str, Any]] = []

    def run_one(event: Any):
        return extract_event_frames(
            {
                "event_id": event.event_id,
                "representative_title": event.representative_title,
                "summary": event.summary,
                "item_ids": list(event.item_ids),
            },
            items_by_id,
            generate,
            date=date_str,
            schemas=schemas,
            samples=samples,
        )

    # 每个事件 2 次调用，串行跑 15 个事件要 90 分钟；并发只影响速度，不影响对齐逻辑
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        results = list(pool.map(run_one, picked))

    for result in results:
        claims.extend(claim.to_dict() for claim in result.claims)
        stats.calls += result.calls
        stats.drops.update(result.drops)
        if result.claims:
            stats.events_with_claims += 1
    stats.claims = len(claims)
    stats.claims_by_type.update(claim["claim_type"] for claim in claims)

    facts_dir = Path(data_root) / "facts"
    facts_dir.mkdir(parents=True, exist_ok=True)
    jsonl = facts_dir / f"frames-{date_str}.jsonl"
    with jsonl.open("w", encoding="utf-8") as handle:
        for claim in claims:
            handle.write(json.dumps(claim, ensure_ascii=False) + "\n")
    manifest = {
        "date": date_str,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "limit": limit,
        "samples": samples,
        "workers": workers,
        "elapsed_sec": round(time.time() - started, 1),
        **stats.to_dict(),
    }
    (facts_dir / f"frames-manifest-{date_str}.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    log.info(
        "Stage 2.6 框架层：%s/%s 个事件有断言，共 %s 条",
        stats.events_with_claims,
        stats.events,
        stats.claims,
    )
    return manifest


__all__ = ["FramesStageStats", "run_frames_stage"]
