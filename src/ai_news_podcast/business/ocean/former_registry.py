"""Stage 2 事件成形的可插拔注册表。

**要解决的分层矛盾**：方案 B 的实现放在 ``business.kg``（依赖 spaCy），而 import-linter
规定 ``business.ocean`` 不能 import ``business.kg``（kg 在 ocean 之上）。可事件成形
又是 ``ocean.build`` 的职责，它必须能调到 B 方案。

**做法（依赖倒置）**：``ocean`` 只提供一个**纯容器**——名字 → 函数，本文件不 import
``kg`` 里的任何东西。B 方案在 ``kg`` 侧实现，然后**主动**调用 ``register_former``
把函数塞进来（方向是 kg → ocean，合法）。``ocean.build`` 只按名字取用。

没注册就调用 → 抛错并说清该在哪注册，而不是静默退回 A 方案（那样 A/B 对比会
在不知情的情况下两边都跑 A）。
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any

log = logging.getLogger(__name__)

# 成形器签名：items, labeled, config, **capabilities → (events, stats)
EventFormer = Callable[..., tuple[list[Any], dict[str, Any]]]

_FORMERS: dict[str, EventFormer] = {}


def register_former(name: str, former: EventFormer) -> None:
    """注册一个事件成形器。同名重复注册以最后一次为准（便于测试替换）。"""
    _FORMERS[name] = former
    log.debug("注册 Stage 2 事件成形器：%s", name)


def get_former(name: str) -> EventFormer:
    """取成形器；没注册直接抛错，不静默回退。"""
    former = _FORMERS.get(name)
    if former is None:
        raise LookupError(
            f"Stage 2 事件成形器 {name!r} 未注册（已注册：{sorted(_FORMERS)}）。"
            "B 方案需要先 import ai_news_podcast.business.kg.triple_events 完成注册。"
        )
    return former


def registered() -> tuple[str, ...]:
    return tuple(sorted(_FORMERS))


def reset_formers() -> None:
    """清空注册（测试用）。"""
    _FORMERS.clear()


__all__ = [
    "EventFormer",
    "get_former",
    "register_former",
    "registered",
    "reset_formers",
]
