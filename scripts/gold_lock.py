#!/usr/bin/env python3
"""推荐金标指纹校验（共用模块）。

为什么要有这个：推荐指标对**标注判据**极其敏感——同一批推荐，换一套标注 prompt，
P 就从 0.65 掉到 0.54（2026-11-29 实测）。判据漂移如果只是悄悄体现在指标上，
后续所有对比都失去意义。

所以所有读金标的脚本都走这里：金标内容和登记的 sha256 对不上就拒绝运行，
让「换了标注」变成一次显式、看得见的失败。

要换金标（新增 / 重标 / 修错）时：
    1. 跑 `scripts/eval_17day.py --accept-new-gold`，它会打印新的指纹
    2. 把指纹贴回本文件的 GOLD_FINGERPRINTS
    3. commit 里写明「为什么换、新旧一致率多少」

用法（在别的脚本里）：

    from gold_lock import GOLD_FILES, guard

    guard()                       # 不通过则打印原因并 sys.exit(2)
    gold = [json.loads(l) for p in GOLD_FILES for l in p.read_text().splitlines() if l.strip()]
"""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# 所有用于计算推荐 P 的金标文件（顺序即优先级：后面的口径更统一）
GOLD_FILES: list[Path] = [
    ROOT / "data/eval/recommend/gold_v1_llm.jsonl",
    ROOT / "data/eval/recommend/gold_8day_pool4_llm.jsonl",
    ROOT / "data/eval/recommend/gold_coarse_grid_llm.jsonl",
    ROOT / "data/eval/recommend/gold_17day_llm.jsonl",
    ROOT / "data/eval/recommend/gold_shortlist_extra_llm.jsonl",
    ROOT / "data/eval/recommend/gold_shortlist_unified_llm.jsonl",
]

GOLD_FINGERPRINTS: dict[str, str] = {
    "gold_v1_llm.jsonl": "5670513040cfc2bf64ff9b29d7360e9fd05964ebd8c36eb3f2db18e4979b1093",
    "gold_8day_pool4_llm.jsonl": "8983f7893b5c87d94b4899e7438819619d5e9f4bb8ed7f722020434795141f37",
    "gold_coarse_grid_llm.jsonl": "1d0766f585e615648cd60c3bbc6a59e8a8f39bdb755c4b640772b19c882b0505",
    "gold_17day_llm.jsonl": "6cc951bdb24bd8630250eb0b77c9343a7b76bb0e1eb8dcef8fc7838da793e882",
    "gold_shortlist_extra_llm.jsonl": (
        "6a969d97098ace231aa0e95de825768540c308b0ac9b00359d22eea2e03343d8"
    ),
    "gold_shortlist_unified_llm.jsonl": (
        "d4af5222f11a888a27a2cf68360a81c85b524a36bbe62f1ef31f45e4de0b2234"
    ),
}


def fingerprint(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def problems(files: list[Path] | None = None) -> list[str]:
    """返回金标与登记指纹不符的问题列表（空表示通过）。"""
    out: list[str] = []
    for path in files if files is not None else GOLD_FILES:
        if not path.is_file():
            out.append(f"缺少金标文件：{path.name}")
            continue
        expected = GOLD_FINGERPRINTS.get(path.name)
        if expected is None:
            out.append(f"{path.name} 未登记指纹（新增金标请补进 gold_lock.GOLD_FINGERPRINTS）")
        elif fingerprint(path) != expected:
            out.append(f"{path.name} 内容已变更：{fingerprint(path)}")
    return out


def guard(*, accept_new: bool = False, exit_code: int = 2) -> None:
    """校验金标；不通过且未指定 accept_new 时直接退出。

    被作为库导入时（例如 ``eval_howto_scope.py`` 里 ``import gold_lock``），
    默认同样生效——**所有读金标的脚本共享一把锁**，不能只锁住一个入口。
    """
    found = problems()
    if not found:
        return
    print("金标文件与登记的指纹不一致：", file=sys.stderr)
    for line in found:
        print(f"  - {line}", file=sys.stderr)
    if not accept_new:
        print(
            "\n判据一变 P 就会平移（实测混用 0.65 -> 统一 0.54），所以这里直接拒绝。\n"
            "若这是有意的变更：加 --accept-new-gold 跑一次，把打印出的指纹贴回\n"
            "scripts/gold_lock.py 的 GOLD_FINGERPRINTS，并在 commit 里写明"
            "「为什么换、新旧一致率多少」。",
            file=sys.stderr,
        )
        raise SystemExit(exit_code)
    print("\n已指定 --accept-new-gold，继续。请把下列指纹更新到 gold_lock.GOLD_FINGERPRINTS：")
    for path in GOLD_FILES:
        if path.is_file():
            print(f'    "{path.name}": "{fingerprint(path)}",')
