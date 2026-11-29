#!/usr/bin/env python3
"""T1/T2 评测脚本：17 天推荐 P@k（k=shortlist_size）+ 标注 P/R。

用法：
    python scripts/eval_17day.py            # 只算推荐 P@k
    python scripts/eval_17day.py --tags     # 同时算标注 P/R（需 label_gold_llm.jsonl）
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ai_news_podcast.business.recommend.base import reference_time_for_day  # noqa: E402

OCEAN = ROOT / "data" / "ocean"
RECO_GOLD = [
    ROOT / "data/eval/recommend/gold_v1_llm.jsonl",
    ROOT / "data/eval/recommend/gold_8day_pool4_llm.jsonl",
    ROOT / "data/eval/recommend/gold_coarse_grid_llm.jsonl",
    ROOT / "data/eval/recommend/gold_17day_llm.jsonl",
    # 2026-11-28 扩标：补齐 17 天里 shortlist 上未判过的 112 个槽位，
    # 已判槽位 141 -> 253，接近项目「≥20 天」的门槛口径
    ROOT / "data/eval/recommend/gold_shortlist_extra_llm.jsonl",
    # 2026-11-28 统一口径重标（同一 prompt，覆盖全部 shortlist 槽位）。
    # 优先于上面几个文件——它们口径不一，混用会让 P 失真 0.11（0.65 -> 0.54）。
    ROOT / "data/eval/recommend/gold_shortlist_unified_llm.jsonl",
]
LABEL_GOLD = ROOT / "data/eval/label_gold_llm.jsonl"

# 金标指纹：判据一变，P 就会平移（2026-11-29 实测：混用口径 0.65 -> 统一口径 0.54）。
# 锁死哈希，让「悄悄换了标注」变成一次显式的、看得见的失败，而不是指标突然变了
# 却没人知道为什么。
#
# 要换金标（新增/重标/修错）时：
#   1. uv run python scripts/eval_17day.py --accept-new-gold
#   2. 把输出里打印的新指纹贴回这里
#   3. commit 里说明「为什么换、新旧一致率多少」
GOLD_FINGERPRINTS = {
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


def verify_gold_fingerprints(*, accept_new: bool = False) -> list[str]:
    """校验金标文件未被改动；返回错误信息列表（空表示通过）。"""
    import hashlib

    problems: list[str] = []
    for path in RECO_GOLD:
        if not path.is_file():
            problems.append(f"缺少金标文件：{path.name}")
            continue
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        expected = GOLD_FINGERPRINTS.get(path.name)
        if expected is None:
            problems.append(f"{path.name} 未登记指纹（新增金标请补进 GOLD_FINGERPRINTS）")
        elif digest != expected:
            problems.append(f"{path.name} 内容已变更：{digest}")
    return problems


# 金标（LLM 自由标注）→ 规则受控枚举 的映射
TECH_MAP = {
    "llm": ["大语言模型", "语言模型", "llm"],
    "agent": ["智能体", "agent"],
    "multimodal": ["多模态", "multimodal"],
    "reasoning": ["推理", "reasoning"],
    "training": ["训练"],
    "inference": ["推理服务", "推理引擎", "inference"],
    "chip": ["芯片", "gpu", "tpu", "算力"],
    "robot": ["机器人", "具身"],
    "autonomous_driving": ["自动驾驶", "智驾", "fsd"],
    "speech": ["语音", "音频", "speech"],
    "vision": ["视觉", "图像", "视频", "vision"],
    "coding": ["代码", "编程", "coding"],
    "rag": ["检索增强", "rag"],
    "safety": ["安全", "隐私", "越狱", "对齐"],
}
TOPIC_MAP = {
    "policy": ["政策", "监管", "法规"],
    "safety": ["安全", "隐私"],
    "business": ["商业", "营收", "市场"],
    "capital": ["融资", "投资", "估值", "ipo", "收购"],
    "research": ["研究", "论文", "成果", "基准"],
    "product": ["发布", "产品", "上线", "开源"],
    "technology": ["技术"],
    "industry": ["行业", "产业"],
    "hardware": ["硬件", "设备", "芯片"],
    "open_source": ["开源"],
    "infrastructure": ["基础设施", "算力", "云"],
    "application": ["应用", "落地"],
}


def _to_enum(values, mapping) -> set[str]:
    out: set[str] = set()
    for value in values or []:
        low = str(value).lower()
        for key, triggers in mapping.items():
            if any(trigger in low for trigger in triggers):
                out.add(key)
    return out


def _load_json(path: Path, default):
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else default


def _ocean_days() -> list[str]:
    return sorted(p.name for p in OCEAN.iterdir() if p.is_dir())


def gate_gold_fingerprints(*, accept_new: bool) -> int:
    """评测前的金标闸门：指纹不符则拒绝运行（返 2），除非显式接受新金标。"""
    problems = verify_gold_fingerprints()
    if not problems:
        return 0
    print("金标文件与脚本登记的指纹不一致：")
    for line in problems:
        print(f"  - {line}")
    if not accept_new:
        print(
            "\n判据一变 P 就会平移（实测混用 0.65 -> 统一 0.54），所以这里直接拒绝。\n"
            "若这是有意的变更：重跑时加 --accept-new-gold，把打印出的指纹贴回\n"
            "GOLD_FINGERPRINTS，并在 commit 里写明「为什么换、新旧一致率多少」。"
        )
        return 2
    import hashlib

    print("\n已指定 --accept-new-gold，继续评测。请把下列指纹更新到 GOLD_FINGERPRINTS：")
    for path in RECO_GOLD:
        if path.is_file():
            print(f'    "{path.name}": "{hashlib.sha256(path.read_bytes()).hexdigest()}",')
    return 0


def eval_recommend(days: list[str], gold_files: list[Path] | None = None) -> dict:
    from ai_news_podcast.business.contracts import Event
    from ai_news_podcast.business.eval.recommend_eval import normalize_title
    from ai_news_podcast.business.recommend.service import recommend

    gold: dict[str, dict[str, dict]] = {}
    for path in gold_files if gold_files is not None else RECO_GOLD:
        if not path.exists():
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            gold.setdefault(str(row.get("date")), {})[normalize_title(row.get("title"))] = row

    rows = []
    total_j = total_p = 0
    for day in days:
        path = OCEAN / day / "events.json"
        if not path.is_file():
            continue
        events = [Event.from_dict(r) for r in json.loads(path.read_text(encoding="utf-8"))]
        by_id = {str(e.event_id): e for e in events}
        shortlist = recommend(
            events,
            config_path=ROOT / "config" / "recommend_v3.yaml",
            reference_time=reference_time_for_day(day),
        )
        judged = positive = 0
        for entry in shortlist:
            event = by_id[str(entry.event_id)]
            row = gold.get(day, {}).get(normalize_title(event.representative_title))
            if not row or row.get("worth_publishing") is None:
                continue
            judged += 1
            positive += int(bool(row["worth_publishing"]))
        total_j += judged
        total_p += positive
        rows.append((day, judged, positive))
    return {"rows": rows, "judged": total_j, "positive": total_p}


# relabel 模式下，按 (tech_stack, topics) 的固定下标取值
TAG_FIELD_INDEX = {"tech_stack": 0, "topics": 1}


def relabel_events(items_dir: Path) -> dict[str, tuple[set[str], set[str]]]:
    """用**当前**词表重新标注，而不是读归档快照里的旧标签。

    为什么需要：归档 events.json 里的标签是当时那次采集打的，词表收紧后
    （2026-11-26 的 tech.yaml / topics.yaml）已有数据不会变，于是评测一直在
    测旧词表——实测同一批 210 条金标，归档口径 tech_stack 精度 0.30，
    用当前词表重算是 0.33。

    标签逐 item 打、再按事件成员取并集；items.json 只在 GHA artifact 里
    （本地 data/ocean 不含），所以目录由 --items-dir 指定，结构为
    ``<items_dir>/<date>/items.json``。
    """
    from ai_news_podcast.business.contracts import Event, Item
    from ai_news_podcast.business.ocean.config import load_ocean_config
    from ai_news_podcast.business.ocean.labels import label_item, load_lexicon

    cfg = load_ocean_config(ROOT / "config" / "ocean_v3.yaml")
    lexicon = load_lexicon(ROOT / "config" / "nlp")
    out: dict[str, tuple[set[str], set[str]]] = {}
    for day in _ocean_days():
        items_path = items_dir / day / "items.json"
        events_path = OCEAN / day / "events.json"
        if not items_path.is_file() or not events_path.is_file():
            continue
        labels_by_item = {
            it.item_id: label_item(it, lexicon, cfg).labels
            for it in (
                Item.from_dict(r) for r in json.loads(items_path.read_text(encoding="utf-8"))
            )
        }
        for row in json.loads(events_path.read_text(encoding="utf-8")):
            event = Event.from_dict(row)
            tech: set[str] = set()
            topics: set[str] = set()
            for item_id in event.item_ids:
                lab = labels_by_item.get(item_id)
                if lab is None:
                    continue
                tech |= set(lab.tech_stack or [])
                topics |= set(lab.topics or [])
            out[str(event.event_id)] = (tech, topics)
    return out


def eval_tags(items_dir: Path | None = None) -> dict | None:
    from ai_news_podcast.business.contracts import Event
    from ai_news_podcast.business.eval.tagging_eval import _multi_metrics, load_gold

    if not LABEL_GOLD.is_file():
        return None
    gold = load_gold(LABEL_GOLD)
    events: dict[str, Event] = {}
    for day in _ocean_days():
        path = OCEAN / day / "events.json"
        if not path.is_file():
            continue
        for row in json.loads(path.read_text(encoding="utf-8")):
            events[str(row["event_id"])] = Event.from_dict(row)
    matched = [r for r in gold if r.event_id in events]
    relabeled = relabel_events(items_dir) if items_dir is not None else None
    out: dict[str, dict] = {}
    for field, mapping in (("tech_stack", TECH_MAP), ("topics", TOPIC_MAP)):
        gold_sets = [_to_enum(r.fields.get(field), mapping) for r in matched]
        if relabeled is not None:
            pred_sets = [
                set(relabeled.get(str(r.event_id), (set(), set()))[TAG_FIELD_INDEX[field]])
                for r in matched
            ]
        else:
            pred_sets = [set(getattr(events[r.event_id].labels, field) or []) for r in matched]
        out[field] = _multi_metrics([sorted(g) for g in gold_sets], [sorted(p) for p in pred_sets])
        # 精度损失来源
        fp: Counter[str] = Counter()
        for g, p in zip(gold_sets, pred_sets, strict=True):
            for item in p - g:
                fp[item] += 1
        out[field]["top_false_positives"] = fp.most_common(6)
    return {"gold": len(gold), "matched": len(matched), "fields": out}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="17 天推荐与标注评测")
    parser.add_argument("--tags", action="store_true", help="同时计算标注 P/R")
    parser.add_argument(
        "--accept-new-gold",
        action="store_true",
        help="金标已变更时仍继续（会用新内容重算，并把指纹打印出来贴回脚本）",
    )
    parser.add_argument(
        "--split-gold",
        action="store_true",
        help="按金标来源分别报告 P（不同文件标注口径不同，混在一起会误导）",
    )
    parser.add_argument(
        "--items-dir",
        default=None,
        help="配合 --tags：用当前词表从 <dir>/<date>/items.json 重算标签，而不是读归档旧标签",
    )
    args = parser.parse_args(argv)

    rc = gate_gold_fingerprints(accept_new=args.accept_new_gold)
    if rc != 0:
        return rc

    reco = eval_recommend(_ocean_days())
    # k 用 shortlist_size 而不是写死 8：标题写 P@8 而实际统计整份 shortlist
    # （2026-11-26 起是 15 条）会让人误读成「前 8 名精确率」。
    from ai_news_podcast.business.recommend.config import RecommendConfig

    k = RecommendConfig.load(ROOT / "config" / "recommend_v3.yaml").rerank.shortlist_size
    print(f"## 推荐 P@{k}（整份 shortlist，empty=未匹配到金标）\n")
    print(f"| 日期 | 已判 | 正例 | P@{k} |")
    print("|---|---|---|---|")
    for day, judged, positive in reco["rows"]:
        rate = f"{positive / judged:.2f}" if judged else "-"
        print(f"| {day} | {judged} | {positive} | {rate} |")
    rate = reco["positive"] / reco["judged"] if reco["judged"] else 0
    print(f"| **合计** | **{reco['judged']}** | **{reco['positive']}** | **{rate:.2f}** |")

    if args.split_gold:
        # 不同金标文件的「正例率」从 26% 到 70% 不等，说明标注口径不同。
        # 合并后的 P 会被口径差异带偏，所以按来源分开报告。
        print("\n## 按金标来源拆分（口径不同，不要混用）\n")
        print("| 金标来源 | 已判 | 正例 | P |")
        print("|---|---|---|---|")
        for path in RECO_GOLD:
            if not path.is_file():
                continue
            sub = eval_recommend(_ocean_days(), [path])
            r_ = sub["positive"] / sub["judged"] if sub["judged"] else 0
            print(f"| {path.name} | {sub['judged']} | {sub['positive']} | {r_:.2f} |")

    if args.tags:
        tags = eval_tags(Path(args.items_dir) if args.items_dir else None)
        if not tags:
            print("\n标注金标缺失，跳过")
            return 0
        print(f"\n## 标注 P/R（金标 {tags['gold']}，匹配 {tags['matched']}）\n")
        print("| 字段 | 精度 | 召回 | F1 | Jaccard |")
        print("|---|---|---|---|---|")
        for field, metrics in tags["fields"].items():
            print(
                f"| {field} | {metrics['micro_precision']:.2f} | "
                f"{metrics['micro_recall']:.2f} | {metrics['micro_f1']:.2f} | "
                f"{metrics['mean_jaccard']:.2f} |"
            )
        print("\n精度损失主要来源（规则标出但金标没有）：\n")
        for field, metrics in tags["fields"].items():
            top = "、".join(f"{k}({v})" for k, v in metrics["top_false_positives"])
            print(f"- **{field}**：{top}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
