"""S4–S7 编辑流水线的配置加载与校验。

配置默认来自 ``config/editorial_v3.yaml``；文件缺失或字段缺失时回落到内置默认值，
保证在任意工作目录下也可用。也兼容 ``stage4:`` / ``stage5:`` / ``commentary:``
子节写法（同名键子节优先）。
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

logger = logging.getLogger(__name__)

DEFAULT_CONFIG_PATH = "config/editorial_v3.yaml"

# LLM 调用约定：prompt -> 模型原文；测试与集成均注入假函数。
LLMCall = Callable[[str], str]

DEFAULT_BANNED_WORDS: tuple[str, ...] = (
    "废话不多说",
    "众所周知",
    "颠覆",
    "炸裂",
    "重磅",
    "王炸",
    "杀疯了",
    "遥遥领先",
    "细思极恐",
)


@dataclass(frozen=True)
class EditorialConfig:
    """S4–S7 的运行参数（不可变，便于测试注入）。"""

    report_top_n: int = 5
    # S6 文稿可用的素材条数。必须独立于 report_top_n：日报只写前几条，
    # 而文稿要在整份 shortlist 里挑（2026-11-27 实测：shortlist 15 条、
    # 却因为复用了 report_top_n 只喂了 8 条给模型）。0 = 跟随 shortlist。
    script_material_n: int = 0
    target_minutes: int = 15
    min_chars: int = 3000
    max_chars: int = 3600
    chapters: int = 4
    min_chapters: int = 3
    max_chapters: int = 4
    min_host_char_ratio: float = 0.25
    max_unmarked_ratio: float = 0.2
    max_rewrites: int = 1
    host_a: str = "林夏"
    host_b: str = "陈默"
    fact_min_chars: int = 150
    fact_max_chars: int = 300
    # 是否把 Stage 2.5 的 A 档事实注入 S4 prompt。
    # 默认关闭：实测 A 档只覆盖 1.5% 的事件，且多为正文已含的冗余信息，
    # 注入后 facts 条数反而下降（见 docs/kg_triple_benchmark_method.md §7）。
    inject_verified_facts: bool = False
    # 是否把「跨期线索」（关系图里的边）注入 S4 prompt；默认关闭。
    inject_timeline: bool = False
    # 注入哪些档位：默认只取严格的 A；写 ("A", "A2") 可连带主语继承的中间档。
    fact_grades: tuple[str, ...] = ("A",)
    banned_words: tuple[str, ...] = DEFAULT_BANNED_WORDS

    @property
    def host_a_tag(self) -> str:
        return "[Host A]"

    @property
    def host_b_tag(self) -> str:
        return "[Host B]"

    @property
    def host_tags(self) -> tuple[str, str]:
        return (self.host_a_tag, self.host_b_tag)


def _pick_int(flat: dict[str, Any], key: str, default: int) -> int:
    try:
        return int(flat.get(key, default))
    except (TypeError, ValueError):
        logger.warning("编辑配置 %s 不是整数，使用默认值 %s", key, default)
        return default


def _pick_float(flat: dict[str, Any], key: str, default: float) -> float:
    try:
        return float(flat.get(key, default))
    except (TypeError, ValueError):
        logger.warning("编辑配置 %s 不是数字，使用默认值 %s", key, default)
        return default


def _pick_bool(flat: dict[str, Any], key: str, default: bool) -> bool:
    raw = flat.get(key, default)
    if isinstance(raw, bool):
        return raw
    if isinstance(raw, str):
        return raw.strip().lower() in ("1", "true", "yes", "on")
    return default


_VALID_GRADES = ("A", "A2", "B")


def _pick_grades(flat: dict[str, Any], default: tuple[str, ...]) -> tuple[str, ...]:
    raw = flat.get("fact_grades")
    if not isinstance(raw, list):
        return default
    picked = tuple(str(item).strip().upper() for item in raw)
    valid = tuple(item for item in picked if item in _VALID_GRADES)
    return valid or default


def _pick_banned_words(flat: dict[str, Any]) -> tuple[str, ...]:
    raw = flat.get("banned_words")
    if not isinstance(raw, list):
        return DEFAULT_BANNED_WORDS
    words = tuple(str(item).strip() for item in raw if str(item).strip())
    return words or DEFAULT_BANNED_WORDS


# 已知的配置键；未列出的键视为拼写错误/死配置，加载时告警而不是静默失效。
_KNOWN_KEYS: frozenset[str] = frozenset(
    {
        "report_top_n",
        "script_material_n",
        "target_minutes",
        "min_chars",
        "max_chars",
        "chapters",
        "min_chapters",
        "max_chapters",
        "min_host_char_ratio",
        "max_unmarked_ratio",
        "max_rewrites",
        "host_a",
        "host_b",
        "fact_min_chars",
        "fact_max_chars",
        # 旧别名：yaml 里写成 max_fact_chars 时也要认（见 _pick_int 的别名回退）
        "min_fact_chars",
        "max_fact_chars",
        "inject_verified_facts",
        "inject_timeline",
        "fact_grades",
        "banned_words",
        "hosts",
    }
)
_SECTION_KEYS: frozenset[str] = frozenset({"stage4", "stage5", "commentary", "hosts"})


def _warn_unknown_keys(flat: dict[str, Any]) -> None:
    unknown = sorted(set(flat) - _KNOWN_KEYS - _SECTION_KEYS)
    if unknown:
        logger.warning(
            "editorial 配置里有本版代码不认识的键（拼写错误会静默失效）：%s", ", ".join(unknown)
        )


def _merge_mapping(data: dict[str, Any]) -> dict[str, Any]:
    """展开 stage4/stage5/commentary 子节；子节键覆盖同名顶层键。"""
    flat: dict[str, Any] = dict(data)
    for section in ("stage4", "stage5", "commentary"):
        sub = data.get(section)
        if isinstance(sub, dict):
            flat.update(sub)
    _warn_unknown_keys(flat)
    return flat


def config_from_mapping(data: dict[str, Any] | None = None) -> EditorialConfig:
    """从已解析的映射构造配置（测试可直接传 dict，不必落盘）。"""
    data = data or {}
    flat = _merge_mapping(data)
    hosts = data.get("hosts") if isinstance(data.get("hosts"), dict) else {}
    host_a = str(hosts.get("host_a") or flat.get("host_a") or "林夏")
    host_b = str(hosts.get("host_b") or flat.get("host_b") or "陈默")
    cfg = EditorialConfig(
        report_top_n=_pick_int(flat, "report_top_n", 5),
        script_material_n=_pick_int(flat, "script_material_n", 0),
        target_minutes=_pick_int(flat, "target_minutes", 15),
        min_chars=_pick_int(flat, "min_chars", 3000),
        max_chars=_pick_int(flat, "max_chars", 3600),
        chapters=_pick_int(flat, "chapters", 4),
        min_chapters=_pick_int(flat, "min_chapters", 3),
        max_chapters=_pick_int(flat, "max_chapters", 4),
        min_host_char_ratio=_pick_float(flat, "min_host_char_ratio", 0.25),
        max_unmarked_ratio=_pick_float(flat, "max_unmarked_ratio", 0.2),
        max_rewrites=_pick_int(flat, "max_rewrites", 1),
        host_a=host_a,
        host_b=host_b,
        fact_min_chars=_pick_int(flat, "fact_min_chars", _pick_int(flat, "min_fact_chars", 150)),
        fact_max_chars=_pick_int(flat, "fact_max_chars", _pick_int(flat, "max_fact_chars", 300)),
        inject_verified_facts=_pick_bool(flat, "inject_verified_facts", False),
        inject_timeline=_pick_bool(flat, "inject_timeline", False),
        fact_grades=_pick_grades(flat, ("A",)),
        banned_words=_pick_banned_words(flat),
    )
    _validate(cfg)
    return cfg


def _validate(cfg: EditorialConfig) -> None:
    """配置自相矛盾时尽早报错，而不是产出不可用的文稿。"""
    if cfg.report_top_n < 1:
        raise ValueError("editorial.report_top_n 必须 >= 1")
    if cfg.script_material_n < 0:
        raise ValueError("editorial.script_material_n 必须 >= 0（0 表示跟随 shortlist）")
    if cfg.min_chars >= cfg.max_chars:
        raise ValueError(
            f"editorial.min_chars({cfg.min_chars}) 必须小于 max_chars({cfg.max_chars})"
        )
    if not 1 <= cfg.min_chapters <= cfg.chapters <= cfg.max_chapters:
        raise ValueError(
            "editorial 章节配置必须满足 1 <= min_chapters <= chapters <= max_chapters，"
            f"当前为 {cfg.min_chapters}/{cfg.chapters}/{cfg.max_chapters}"
        )
    if not 0.0 < cfg.min_host_char_ratio < 0.5:
        raise ValueError("editorial.min_host_char_ratio 必须在 (0, 0.5) 之间")
    if not 0.0 <= cfg.max_unmarked_ratio <= 1.0:
        raise ValueError("editorial.max_unmarked_ratio 必须在 [0, 1] 之间")
    if cfg.max_rewrites < 0:
        raise ValueError("editorial.max_rewrites 必须 >= 0")
    if not cfg.host_a or not cfg.host_b or cfg.host_a == cfg.host_b:
        raise ValueError("editorial.hosts 需要两个不同的主持人名字")


def load_config(config_path: str | Path | None = DEFAULT_CONFIG_PATH) -> EditorialConfig:
    """读取 YAML 配置；文件不存在时记 warning 并回落到内置默认值。"""
    path = Path(config_path) if config_path else Path(DEFAULT_CONFIG_PATH)
    if not path.is_file():
        logger.warning("编辑配置不存在，使用内置默认值: %s", path)
        return config_from_mapping({})
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise ValueError(f"读取编辑配置失败: {path}: {exc}") from exc
    if raw is None:
        return config_from_mapping({})
    if not isinstance(raw, dict):
        raise TypeError(f"编辑配置必须是 YAML 映射: {path}")
    return config_from_mapping(raw)
