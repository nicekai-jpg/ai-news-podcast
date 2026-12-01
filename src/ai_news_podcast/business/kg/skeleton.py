"""三元组抽取的核心句法处理：把一句话剥成「实体—关系—实体」的骨架。

**为什么要这一层**（2026-11-30 实测发现）：

    原句：腾讯云收入同比增长了 12%
    裸 spaCy 给：主语=['同比']  宾语=[]          ← 主语认成了状语
    期望：      主语=腾讯云收入  谓词=增长  宾语=12%

    原句：英伟达第三季度营收达到 570 亿美元
    裸 spaCy 给：主语=['营收']  宾语=['亿']      ← "570 亿美元" 被切成三个词
    期望：      主语=英伟达营收  谓词=达到  宾语=570亿美元

根因是两个：数值被切碎、复合名词（公司+指标）被拆开、状语抢了主语位置。
这一层在**依存解析之前**把这三件事修好，解析器拿到的就是干净的骨架。

三层处理：

    ① 数值合并    570 / 亿 / 美元  →  570亿美元（一个 token）
    ② 名词短语合并  腾讯云 / 收入   →  腾讯云收入（一个 token）
    ③ 骨架判定    主语必须是实体或指标名词；状语（同比/去年）不认作主语
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import yaml

DEFAULT_METRICS_PATH = "config/nlp/metrics.yaml"

# 数值 + 单位：(数字)(量级?)(单位?)
_NUMERIC_RE = re.compile(
    r"(?P<num>\d+(?:\.\d+)?)\s*"
    r"(?P<scale>万亿|亿|万|千|百)?\s*"
    r"(?P<unit>美元|人民币|元|港元|欧元|日元|%|％|个百分点|倍|台|张|辆|人|名|卡|次|折|亿参数|万亿参数)?"
)
# 中文数字（一季度/四倍 这类），只处理 <100 的小数
_CN_NUM = {
    "一": 1,
    "二": 2,
    "两": 2,
    "三": 3,
    "四": 4,
    "五": 5,
    "六": 6,
    "七": 7,
    "八": 8,
    "九": 9,
    "十": 10,
}

# 状语/时间词：出现在主语位置时一律不当主语
_ADVERBIAL_WORDS = frozenset(
    {
        "同比",
        "环比",
        "今年",
        "去年",
        "明年",
        "本季度",
        "上季度",
        "本年度",
        "上半年",
        "下半年",
        "第三季度",
        "第二季度",
        "第一季度",
        "第四季度",
        "目前",
        "当前",
        "此外",
        "同时",
        "另外",
        "截至目前",
        "据",
        "根据",
        "按照",
        "经过",
    }
)

# 指标名词后缀：X收入 / X营收 / X用户 / X规模 → 复合主语
_METRIC_SUFFIXES = (
    "收入",
    "营收",
    "营业收入",
    "净利",
    "净利润",
    "利润",
    "营收",
    "用户",
    "用户数",
    "月活",
    "日活",
    "规模",
    "份额",
    "市占率",
    "占比",
    "增速",
    "增长率",
    "价格",
    "定价",
    "成本",
    "参数量",
    "得分",
    "准确率",
    "成功率",
    "排名",
)


@dataclass(frozen=True)
class MetricTerm:
    id: str
    name: str
    aliases: tuple[str, ...]
    metric: str


@lru_cache(maxsize=4)
def load_metrics(path: str | Path = DEFAULT_METRICS_PATH) -> tuple[MetricTerm, ...]:
    file = Path(path)
    if not file.is_file():
        return ()
    data = yaml.safe_load(file.read_text(encoding="utf-8")) or {}
    rows: list[MetricTerm] = []
    for row in data.get("metrics") or []:
        if not isinstance(row, dict) or not row.get("id"):
            continue
        name = str(row.get("name") or row["id"])
        aliases = tuple(str(x) for x in (row.get("aliases") or []) if x)
        rows.append(
            MetricTerm(
                id=str(row["id"]),
                name=name,
                aliases=(name, *aliases),
                metric=str(row.get("metric") or ""),
            )
        )
    return tuple(rows)


def metric_vocab(metrics: tuple[MetricTerm, ...]) -> set[str]:
    """指标词表：用于分词前把「收入」这类成分并进复合主语。"""
    words: set[str] = set()
    for term in metrics:
        for alias in term.aliases:
            if len(alias) >= 2:
                words.add(alias)
    # **不要**把 _METRIC_SUFFIXES 的全部后缀都加进分词合并词表。
    # 2026-12-01 踩过：「推出」+「规模」会被拼成「推出规模」，把动词吞掉，
    # 整句句法全乱。这里只收 metrics.yaml 里显式列出的指标别名。
    return words


_BARE_SCALE = frozenset({"万亿", "亿", "万", "千", "百"})
_BARE_UNIT = frozenset(
    {
        "美元",
        "人民币",
        "元",
        "港元",
        "欧元",
        "日元",
        "%",
        "％",
        "个百分点",
        "倍",
        "台",
        "张",
        "辆",
        "人",
        "名",
        "卡",
        "次",
        "折",
    }
)


def merge_numeric_tokens(words: list[str]) -> list[str]:
    """把相邻的数字 + 量级 + 单位合并成一个 token。

    分词后「570 亿美元」会变成 ['570','亿','美元'] 三个词，必须合回去，
    否则依存解析拿到的宾语是「亿」而不是「570亿美元」（2026-11-30 实测）。

    规则：以数字开头，后面紧跟的量级/单位词都并进来；遇到非量级非单位就停。
    只做合并，不改顺序，不动其他 token。
    """
    merged: list[str] = []
    index = 0
    while index < len(words):
        word = words[index].strip()
        if not _NUMERIC_RE.fullmatch(word):
            merged.append(words[index])
            index += 1
            continue
        buffer = word
        cursor = index + 1
        while cursor < len(words):
            nxt = words[cursor].strip()
            if nxt in _BARE_SCALE or nxt in _BARE_UNIT:
                buffer += nxt
                cursor += 1
                continue
            break
        merged.append(buffer)
        index = cursor
    return merged


def merge_compound_subject(words: list[str], metric_words: set[str]) -> list[str]:
    """把「公司 + 指标」这类相邻词合并成一个名词短语。

    「腾讯云」「收入」→「腾讯云收入」；「英伟达」「营收」→「英伟达营收」。
    只合并在本句里紧邻、且后一个是指标词的情况，避免过度合并。
    """
    if not metric_words:
        return list(words)
    merged: list[str] = []
    index = 0
    while index < len(words):
        current = words[index]
        nxt = words[index + 1] if index + 1 < len(words) else ""
        if nxt and nxt in metric_words and not _is_punct(current):
            merged.append(current + nxt)
            index += 2
            continue
        merged.append(current)
        index += 1
    return merged


def _is_punct(text: str) -> bool:
    return bool(text) and all(not ch.isalnum() for ch in text)


def normalize_numeric(text: str) -> tuple[float | None, str]:
    """把「570亿美元」「12%」「四倍」这类文本拆成 (数值, 单位)。

    拆不出来返回 (None, "")。数值只做换算到基本单位（亿 → ×1e8），币种留在单位串里。
    """
    value = (text or "").strip()
    if not value:
        return None, ""
    match = _NUMERIC_RE.fullmatch(value)
    if match:
        number = float(match.group("num"))
        scale = match.group("scale") or ""
        unit = match.group("unit") or ""
        factor = {"万亿": 1e12, "亿": 1e8, "万": 1e4, "千": 1e3, "百": 1e2}.get(scale, 1.0)
        return number * factor, unit
    # 中文小数字：三倍 / 四倍 / 一季度
    if len(value) == 2 and value[0] in _CN_NUM and value[1] in ("倍", "%", "％"):
        return float(_CN_NUM[value[0]]), value[1]
    return None, ""


def is_adverbial(word: str) -> bool:
    """状语/时间词：不能当主语。"""
    text = (word or "").strip()
    return text in _ADVERBIAL_WORDS


def metric_of(word: str, metrics: tuple[MetricTerm, ...]) -> MetricTerm | None:
    """判断一个词是不是指标名词（或复合主语的后半段）。"""
    text = (word or "").strip()
    if not text:
        return None
    for term in metrics:
        for alias in term.aliases:
            if text == alias or text.endswith(alias):
                return term
    for suffix in _METRIC_SUFFIXES:
        if text.endswith(suffix) or text == suffix:
            return MetricTerm(id=suffix, name=suffix, aliases=(suffix,), metric="")
    return None


__all__ = [
    "MetricTerm",
    "is_adverbial",
    "load_metrics",
    "merge_compound_subject",
    "merge_numeric_tokens",
    "metric_of",
    "metric_vocab",
    "normalize_numeric",
]
