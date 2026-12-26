#!/usr/bin/env python3
"""NAS 运维脚本：S1–S5 已成功、仅 S6（播客文稿）或之后失败时，从已有产物续跑 S6–S7。

只读 data/raw、data/ocean、data/selection、data/editorial 已有产物，不重跑采集和推荐。
可单独放宽 S6 的客户端超时，用于 MiniMax 高峰期长文稿生成超时的补跑。
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import time
from pathlib import Path
from typing import Any

import yaml

from ai_news_podcast.business.contracts import Commentary, Event, Fact, ShortlistEntry
from ai_news_podcast.business.editorial.config import load_config as load_editorial_config
from ai_news_podcast.business.editorial.prompts import select_script_material
from ai_news_podcast.business.editorial.review import build_podcast_review
from ai_news_podcast.business.editorial.script import build_script, script_evidence_text
from ai_news_podcast.business.pipeline.v3_runner_service import (
    _append_coverage,
    _broadcast_event_ids,
    _write_json,
    build_brief_compat,
    load_item_evidence,
    make_llm_call,
)
from ai_news_podcast.data.config.loader_dao import load_config


class _RawReview:
    """把磁盘上的点评 JSON 包装成 build_brief_compat 需要的 to_dict 对象。"""

    def __init__(self, data: dict[str, Any]) -> None:
        self._data = data

    def to_dict(self) -> dict[str, Any]:
        return self._data


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _commentary_from_dict(row: dict[str, Any]) -> Commentary:
    known = set(Commentary.__dataclass_fields__)
    data = {k: v for k, v in row.items() if k in known}
    data["facts"] = [
        Fact(**{k: v for k, v in fact.items() if k in Fact.__dataclass_fields__})
        for fact in (row.get("facts") or [])
        if isinstance(fact, dict)
    ]
    return Commentary(**data)


def main() -> int:  # noqa: PLR0915 - 单次补跑入口，顺序参数解析与阶段调用保持线性
    ap = argparse.ArgumentParser()
    ap.add_argument("date")
    ap.add_argument("--root", default="/app")
    ap.add_argument("--s6-timeout", type=int, default=1500)
    ap.add_argument("--s6-retries", type=int, default=1)
    ap.add_argument("--s7-timeout", type=int, default=600)
    ap.add_argument("--s6-no-stream", action="store_true", help="改用普通非流式调用（默认流式）")
    args = ap.parse_args()

    root = Path(args.root)
    data_root = root / "data"
    config_root = root / "config"
    date_str = args.date
    ocean_dir = data_root / "ocean" / date_str
    editorial_dir = data_root / "editorial" / date_str
    script_path = root / "site" / "episodes" / f"{date_str}.txt"

    events = [Event.from_dict(row) for row in _read_json(ocean_dir / "events.json")]
    shortlist = [
        ShortlistEntry(**{k: v for k, v in row.items() if k in ShortlistEntry.__dataclass_fields__})
        for row in _read_json(data_root / "selection" / date_str / "shortlist.json")
    ]
    report_rows = [_commentary_from_dict(row) for row in _read_json(editorial_dir / "report.json")]
    report_review_path = editorial_dir / "report_review.json"
    report_review = (
        _RawReview(_read_json(report_review_path)) if report_review_path.exists() else None
    )
    item_evidence = load_item_evidence(ocean_dir)
    editorial_cfg = config_root / "editorial_v3.yaml"

    cfg = load_config(root / "config" / "config.yaml")
    pipeline_cfg = yaml.safe_load((config_root / "pipeline_v3.yaml").read_text(encoding="utf-8"))
    pipeline_cfg = pipeline_cfg or {}
    stage_models = (pipeline_cfg.get("llm") or {}).get("stage_models") or {}
    llm_cfg = dataclasses.replace(
        cfg.llm,
        stage_models={**cfg.llm.stage_models, **{str(k): str(v) for k, v in stage_models.items()}},
    )
    stage_options = {
        str(k): dict(v)
        for k, v in ((pipeline_cfg.get("llm") or {}).get("stage_options") or {}).items()
        if isinstance(v, dict)
    }
    stage_options.setdefault("stage6", {}).update(
        {"timeout": args.s6_timeout, "max_retries": args.s6_retries}
    )
    stage_options.setdefault("stage7", {})["timeout"] = args.s7_timeout

    def llm_for(stage: str):
        return make_llm_call(llm_cfg, stage, stage_options.get(stage))

    def stream_s6_call(prompt: str) -> str:
        """S6 走流式调用：能打印首 token/进度，避免非流式长请求整段无回应。"""
        from openai import OpenAI

        api_key = os.environ.get(llm_cfg.api_key_env, "").strip()
        if not api_key:
            raise RuntimeError(f"缺少环境变量 {llm_cfg.api_key_env}")
        opts = stage_options.get("stage6", {})
        model = llm_cfg.resolve_model("stage6")
        client = OpenAI(
            api_key=api_key,
            base_url=llm_cfg.base_url,
            timeout=args.s6_timeout,
            max_retries=0,
        )
        print(
            f"[resume] S6 流式请求 model={model} prompt_chars={len(prompt)} "
            f"max_tokens={opts.get('max_output_tokens', 24576)} timeout={args.s6_timeout}s",
            flush=True,
        )
        t0 = time.time()
        stream = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            temperature=opts.get("temperature", 0.4),
            max_tokens=opts.get("max_output_tokens", 24576),
            stream=True,
        )
        content_parts: list[str] = []
        reasoning_chars = 0
        last_log = t0
        first_reasoning_at: float | None = None
        first_content_at: float | None = None
        finish_reason = None
        for chunk in stream:
            now = time.time()
            if now - t0 > args.s6_timeout:
                raise TimeoutError(f"S6 流式总耗时超过 {args.s6_timeout}s")
            if not chunk.choices:
                continue
            delta = chunk.choices[0].delta
            reasoning = getattr(delta, "reasoning_content", None)
            if reasoning:
                reasoning_chars += len(reasoning)
                if first_reasoning_at is None:
                    first_reasoning_at = now
                    print(f"[resume] S6 首个 reasoning token +{now - t0:.1f}s", flush=True)
            if delta.content:
                if first_content_at is None:
                    first_content_at = now
                    print(f"[resume] S6 首个正文 token +{now - t0:.1f}s", flush=True)
                content_parts.append(delta.content)
            if chunk.choices[0].finish_reason:
                finish_reason = chunk.choices[0].finish_reason
            if now - last_log >= 30:
                last_log = now
                print(
                    f"[resume] S6 生成中 +{now - t0:.0f}s reasoning={reasoning_chars} "
                    f"content={sum(len(x) for x in content_parts)}",
                    flush=True,
                )
        text = "".join(content_parts).strip()
        print(
            f"[resume] S6 流式结束 +{time.time() - t0:.0f}s content_chars={len(text)} "
            f"reasoning_chars={reasoning_chars} finish_reason={finish_reason}",
            flush=True,
        )
        if not text:
            raise RuntimeError(f"S6 流式返回空正文 finish_reason={finish_reason}")
        return text

    print(
        f"[resume] S6 开始 date={date_str} events={len(events)} shortlist={len(shortlist)} "
        f"timeout={args.s6_timeout}s retries={args.s6_retries} "
        f"stream={not args.s6_no_stream}",
        flush=True,
    )
    script_text = build_script(
        shortlist,
        events,
        item_evidence,
        llm_for("stage6") if args.s6_no_stream else stream_s6_call,
        config_path=editorial_cfg,
        radar_text="",
    )
    script_path.parent.mkdir(parents=True, exist_ok=True)
    script_path.write_text(script_text + "\n", encoding="utf-8")
    print(f"[resume] S6 完成：{script_path} ({len(script_text)} 字)", flush=True)

    evidence_for_review = script_evidence_text(
        shortlist, events, item_evidence, load_editorial_config(editorial_cfg)
    )
    print("[resume] S7 开始", flush=True)
    podcast_review = build_podcast_review(
        script_text,
        report_rows,
        events,
        llm_for("stage7"),
        config_path=editorial_cfg,
        evidence_text=evidence_for_review,
    )
    podcast_review_path = _write_json(
        editorial_dir / "podcast_review.json", podcast_review.to_dict()
    )
    print(f"[resume] S7 完成：{podcast_review_path}", flush=True)

    script_events = select_script_material(shortlist, events, load_editorial_config(editorial_cfg))
    brief = build_brief_compat(
        date_str=date_str,
        events=events,
        shortlist=shortlist,
        ocean_dir=ocean_dir,
        report_rows=report_rows,
        report_review=report_review,
        podcast_review=podcast_review,
        radar=None,
    )
    brief_path = _write_json(data_root / "briefs" / f"brief_{date_str}.json", brief)
    print(f"[resume] 兼容 brief：{brief_path}", flush=True)

    _append_coverage(
        ledger_path=Path(
            pipeline_cfg.get("pipeline", {}).get("coverage_ledger", "data/coverage/ledger.json")
        )
        if not Path(
            pipeline_cfg.get("pipeline", {}).get("coverage_ledger", "data/coverage/ledger.json")
        ).is_absolute()
        else Path(pipeline_cfg.get("pipeline", {}).get("coverage_ledger")),
        date_str=date_str,
        shortlist=shortlist,
        events=events,
        ocean_dir=ocean_dir,
        event_ids=_broadcast_event_ids(script_events, report_rows),
    )
    print("[resume] 覆盖账本已更新", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
