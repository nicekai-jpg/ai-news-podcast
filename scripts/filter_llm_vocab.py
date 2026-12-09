#!/usr/bin/env python3
"""把 LLM 词表过滤成可入图的候选词，并出覆盖率报告（不改生产 config）。

过滤口径（写死）：
- 频次 >= 2（砍 68% 单例）
- 路径/代码样式（以 / 开头或结尾、含 =:{}[]<>|）
- 非专名 product：含空格且每个词都是通用中文词（用白名单判定，宁可保留）

用法::

    uv run python scripts/filter_llm_vocab.py \
        --vocab data/nlp_exp/out/vocab.json \
        --out data/eval/pool_gold/vocab_filtered.json
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
GENERIC_WORDS = frozenset(
    {"AI", "模式", "客服", "系统", "概览", "模型", "智能体", "应用", "服务", "平台", "工具"}
)


def is_junk(term: str) -> str:
    if term.startswith("/") or term.endswith("/"):
        return "path"
    if re.search(r"[=:{}()\[\]<>|]", term):
        return "code"
    if re.match(r"^[\d.\-]+$", term):
        return "num"
    if " " in term and all(word in GENERIC_WORDS for word in term.split()):
        return "generic"
    return ""


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--vocab", default="data/nlp_exp/out/vocab.json")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    vocab = json.loads((ROOT / args.vocab).read_text(encoding="utf-8"))
    freq: dict[str, int] = vocab["freq"]
    types: dict[str, str] = vocab["types"]
    kept: dict[str, dict[str, Any]] = {}
    dropped: dict[str, list[str]] = {}
    for term in vocab["all"]:
        why = is_junk(term)
        if not why and freq.get(term, 0) < 2:
            why = "singleton"
        if why:
            dropped.setdefault(why, []).append(term)
        else:
            kept[term] = {"type": types.get(term, "other"), "freq": freq.get(term, 0)}
    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(
            {"terms": kept, "dropped_counts": {k: len(v) for k, v in dropped.items()}},
            ensure_ascii=False,
            indent=1,
        ),
        encoding="utf-8",
    )
    print(
        f"词表 {len(vocab['all'])} → 保留 {len(kept)}，丢弃 "
        + ", ".join(f"{k}={len(v)}" for k, v in sorted(dropped.items()))
    )
    print(f"已写 {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
