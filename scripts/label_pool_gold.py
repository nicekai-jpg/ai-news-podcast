#!/usr/bin/env python3
"""用「每日新闻池」标推荐金标，而不是只标 A 方案选出来的那 15 条。

为什么需要这个（2026-12-07 定）：
之前的 A/B 对比只标了 A 的候选池（gold_17day 8 条/天、shortlist_unified 15 条/天），
拿它当标尺等于让 B 考 A 的卷子——B 选中的条目大多没标过，`eval_17day.py` 会按标题
匹配不上直接跳过、不计分母，两边分母不同，指标不可比。

这里改成：把某几天 events.json 的**全部事件**都标一遍（worth_publishing），
A/B 各自从同一个池子里选 top15，再用这份池子金标打分。标尺独立于两套方案。

两种用法：

    # 1) 建队列（按 event_id 跨天去重）
    uv run python scripts/label_pool_gold.py --build-queue \
        --days 2026-11-19 2026-11-20 2026-11-21 2026-11-22 2026-11-23 \
        --queue-out data/eval/pool_gold/queue_5day.jsonl

    # 2) 标注（可断点续跑：已有 worth 的 event_id 会跳过）
    uv run python scripts/label_pool_gold.py --queue data/eval/pool_gold/queue_5day.jsonl \
        --out data/eval/pool_gold/labels_j1.jsonl \
        --base http://127.0.0.1:3425/v1 --model commandcode-plan/deepseek/deepseek-v4.1-flash

判定口径直接用 `scripts/kg_recommend_gold.py` 的 PROMPT（与 17 天金标同一套判据），
只换判分模型。池子金标**不复用** 17 天金标，避免金标自带 A 的选材偏好。
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from kg_recommend_gold import PROMPT  # noqa: E402

OCEAN = ROOT / "data" / "ocean"


def build_queue(days: list[str], out: Path) -> int:
    """把每天事件池的全部事件按 event_id 去重后写队列。"""
    seen: dict[str, dict] = {}
    for day in days:
        path = OCEAN / day / "events.json"
        if not path.is_file():
            print(f"缺少 {path}，跳过")
            continue
        events = json.loads(path.read_text(encoding="utf-8"))
        added = 0
        for event in events:
            event_id = str(event.get("event_id") or "")
            title = str(event.get("representative_title") or "").strip()
            if not event_id or not title or event_id in seen:
                continue
            seen[event_id] = {
                "event_id": event_id,
                "date": day,
                "title": title,
                "summary": str(event.get("summary") or ""),
                "ai_relevance": str((event.get("labels") or {}).get("ai_relevance") or ""),
            }
            added += 1
        print(f"{day}: 池内 {len(events)}，新增 {added}")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in seen.values()) + "\n",
        encoding="utf-8",
    )
    print(f"队列 {len(seen)} 条 → {out}")
    return 0


def batch_prompt(rows: list[dict]) -> str:
    lines = []
    for index, row in enumerate(rows):
        title = str(row.get("title") or "")[:120]
        summary = str(row.get("summary") or "")[:220]
        lines.append(
            f'{{"i": {index}, "title": {json.dumps(title, ensure_ascii=False)}, '
            f'"summary": {json.dumps(summary, ensure_ascii=False)}}}'
        )
    return PROMPT.format(items="\n".join(lines))


def parse(raw: str | None) -> list[dict]:
    if not raw:
        return []
    text = re.sub(r"^```(?:json)?|```$", "", raw.strip(), flags=re.M).strip()
    start, end = text.find("["), text.rfind("]")
    if start < 0 or end < start:
        return []
    try:
        data = json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        return []
    return [row for row in data if isinstance(row, dict)]


def judge(
    prompt: str, base: str, model: str, temperature: float, api_key_env: str = ""
) -> str | None:
    import httpx

    key = os.environ.get(api_key_env) if api_key_env else ""
    headers = {"Authorization": f"Bearer {key}"} if key else {}
    try:
        response = httpx.post(
            f"{base.rstrip('/')}/chat/completions",
            headers=headers,
            json={
                "model": model,
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": 8192,
                "temperature": temperature,
            },
            timeout=300,
        )
        response.raise_for_status()
        return response.json()["choices"][0]["message"].get("content") or ""
    except Exception as exc:
        print(f"  批次失败：{exc}", flush=True)
        return None


def label_rows(rows: list[dict], args: argparse.Namespace, done: dict[str, dict]) -> None:
    """批量标注并把结果写进 ``done``（原地累积，便于断点续跑）。"""
    pending = [row for row in rows if str(row["event_id"]) not in done]
    if args.limit:
        pending = pending[: args.limit]
    print(f"待标注 {len(pending)} 条，batch={args.batch} workers={args.workers} model={args.model}")
    batches = [pending[i : i + args.batch] for i in range(0, len(pending), args.batch)]
    started = time.monotonic()
    finished = 0

    def one(chunk: list[dict]) -> list[dict]:
        prompt = batch_prompt(chunk)
        parsed: list[dict] = []
        for _ in range(args.retries + 1):
            parsed = parse(judge(prompt, args.base, args.model, args.temperature, args.api_key_env))
            if parsed:
                break
        by_index = {int(item.get("i", -1)): item for item in parsed}
        return [
            {
                "event_id": row["event_id"],
                "date": row.get("date"),
                "title": row.get("title"),
                "worth_publishing": (by_index.get(index) or {}).get("worth"),
                "why": (by_index.get(index) or {}).get("why", ""),
                "ai_relevance": row.get("ai_relevance"),
                "judge_model": args.model,
            }
            for index, row in enumerate(chunk)
        ]

    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futures = {pool.submit(one, chunk): chunk for chunk in batches}
        for future in as_completed(futures):
            for row in future.result():
                done[str(row["event_id"])] = row
            finished += 1
            if finished % 20 == 0 or finished == len(batches):
                print(
                    f"  {finished}/{len(batches)} 批（{time.monotonic() - started:.0f}s）",
                    flush=True,
                )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--build-queue", action="store_true")
    ap.add_argument("--days", nargs="*", default=[])
    ap.add_argument("--queue", default="")
    ap.add_argument("--queue-out", default="data/eval/pool_gold/queue.jsonl")
    ap.add_argument("--out", default="data/eval/pool_gold/labels.jsonl")
    ap.add_argument("--base", default="http://127.0.0.1:3425/v1")
    ap.add_argument("--model", default="commandcode-plan/deepseek/deepseek-v4.1-flash")
    ap.add_argument("--batch", type=int, default=10)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--retries", type=int, default=2)
    ap.add_argument("--api-key-env", default="", help="鉴权环境变量名，如 MINIMAX_API_KEY")
    args = ap.parse_args(argv)

    if args.build_queue:
        if not args.days:
            raise SystemExit("--build-queue 需要 --days")
        return build_queue(args.days, Path(args.queue_out))
    if not args.queue:
        raise SystemExit("需要 --queue（或用 --build-queue 建队列）")

    rows = [
        json.loads(line)
        for line in Path(args.queue).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    out_path = Path(args.out)
    done: dict[str, dict] = {}
    if out_path.exists():
        for line in out_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                if row.get("worth_publishing") is not None:
                    done[str(row["event_id"])] = row
        print(f"续跑：已有 {len(done)} 条判定")

    label_rows(rows, args, done)

    ordered = [done[str(row["event_id"])] for row in rows if str(row["event_id"]) in done]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in ordered) + "\n",
        encoding="utf-8",
    )
    valid = [row for row in ordered if row.get("worth_publishing") is not None]
    true_n = sum(1 for row in valid if row["worth_publishing"])
    print(
        f"完成：{len(valid)}/{len(rows)} 有效判定，worth=true {true_n} "
        f"({true_n / max(1, len(valid)):.0%}) → {out_path}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
