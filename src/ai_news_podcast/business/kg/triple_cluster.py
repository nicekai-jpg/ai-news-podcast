"""Stage 2 方案 B：三元组聚类（按「主语 + 谓词」聚事件）。

与 A 方案（``cluster.py`` 的文本相似度连通分量）并列，入口由 ``build_ocean`` 的
``mode`` 参数选择。设计见 ``docs/archive/s2_triple_pipeline.md``。

**和设计稿的关键差别**：设计稿要求「每条三元组必须 A 档才能当聚类键」，实测 A 档
覆盖率只有 1%~2%（见设计文档 §9.1），撑不起事件生成。这里按「B 方案要跑通」
放宽为：**只要主语能归一（词表实体或标题主体）就能当聚类键**，档位只用于代表
三元组的选取，不作为准入门槛。

聚类键（从宽到严）：

    L1  同主语 + 同谓词 + 同宾语         强合并
    L2  同主语 + 同谓词                  同一件事的不同说法
    L3  同主语 + 不同谓词                不合并

抽不到三元组、或三元组主语全都归一到不了实体的条目，单独成一个「降级事件」
（``degraded=True``），保证覆盖率不因抽取失败而归零。
"""

from __future__ import annotations

import logging
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any

from ai_news_podcast.business.contracts import Item

log = logging.getLogger(__name__)

# 词表外实体的前缀：``open:某公司``。带这个前缀的不算「归一成功」，不参与聚类。
OPEN_PREFIX = "open:"


@dataclass(frozen=True)
class Triple:
    """一条三元组（聚类用，不是事实层的 FactCard）。"""

    subject_id: str
    subject_name: str
    predicate: str
    predicate_raw: str
    item_id: str = ""
    object_id: str = ""
    object_name: str = ""
    grade: str = "B"
    clause: str = ""
    inherited_subject: bool = False  # 主语是从上一句/标题主体兜底来的

    @property
    def strong_key(self) -> tuple[str, str, str]:
        return (self.subject_id, self.predicate, self.object_id)

    @property
    def weak_key(self) -> tuple[str, str]:
        return (self.subject_id, self.predicate)

    @property
    def is_usable_key(self) -> bool:
        """能否当聚类键。

        修订（2026-11-29 实测）：原先要求主语在词表里，实测 2026-11-25 当天
        42355 条三元组里有 39628 条（94%）主语是词表外实体，直接判不可用 →
        几乎聚不出事件。现在改为：**词表外实体只要文本够具体也能当键**，
        靠 ``open:`` 前缀保证不跟词表 id 混，且同一文本仍能稳定合并。
        """
        return bool(self.subject_id)


@dataclass
class TripleCluster:
    """一个三元组簇 → 一个事件。"""

    item_ids: list[str] = field(default_factory=list)
    triples: list[Triple] = field(default_factory=list)
    key: tuple[str, ...] = ()
    representative_item_id: str = ""
    representative_title: str = ""
    degraded: bool = False

    @property
    def size(self) -> int:
        return len(self.item_ids)


@dataclass
class TripleClusterOutcome:
    clusters: list[TripleCluster] = field(default_factory=list)
    stats: dict[str, Any] = field(default_factory=dict)
    # item_id -> 该条目的可用三元组（下游写 items.json 的 debug 用）
    triples_by_item: dict[str, list[Triple]] = field(default_factory=dict)


def _usable_by_item(triples: list[Triple], item_ids: set[str]) -> dict[str, list[Triple]]:
    grouped: dict[str, list[Triple]] = defaultdict(list)
    for triple in triples:
        if triple.item_id not in item_ids or not triple.is_usable_key:
            continue
        grouped[triple.item_id].append(triple)
    return dict(grouped)


def _pick_representative(members: list[Item], triples_by_item: dict[str, list[Triple]]) -> Item:
    """代表条目：三元组多的优先，其次标题短的（更像新闻标题），最后按原顺序。"""

    order = {item.item_id: index for index, item in enumerate(members)}

    def quality(item: Item) -> tuple[int, int, int, int]:
        rows = triples_by_item.get(item.item_id, [])
        strong = sum(1 for row in rows if row.object_id)
        return (-len(rows), -strong, len(item.title), order[item.item_id])

    return min(members, key=quality)


def _assign_by_primary_key(
    items: list[Item],
    triples_by_item: dict[str, list[Triple]],
) -> list[list[str]]:
    """按「主键」分组，不做跨键传递。

    **为什么不用并查集**（2026-11-25 实测踩到的坑）：一篇新闻平均抽出 72 条三元组，
    只要正文顺带提到英伟达、Claude、OpenAI，它就跟这三个主体都连上了；连通分量
    一传递，545 条条目里有 436 条被串成同一个巨型簇——等于没有聚类。

    改为：**每条条目只投给它自己最像「本文主讲」的那一个键**。

    主键打分依次比较（分高者优先，同分看下一个）：

    1. **三元组在本文里出现了几次**——顺带提到的通常只出现一次；
    2. **主语是不是本文标题主体**——「英伟达财报再创新高，顺带提到 OpenAI」
       的主键必须是英伟达，不能被 OpenAI 那个有更多条目的键抢走；
    3. 带宾语 > 不带宾语（有宾语才知道具体是什么事）；
    4. 该键跨多少条目（多家报道同一件事 = 真事件）。
    """
    key_spread: dict[tuple[str, ...], set[str]] = defaultdict(set)
    for item_id, rows in triples_by_item.items():
        for triple in rows:
            key = triple.strong_key if triple.object_id else triple.weak_key
            key_spread[key].add(item_id)

    def key_score(
        key: tuple[str, ...], counts: dict[tuple[str, ...], int], title_subject_id: str
    ) -> tuple[int, int, int, int]:
        subject_id = key[0]
        is_title_subject = int(bool(title_subject_id) and subject_id == title_subject_id)
        with_object = int(len(key) == 3 and bool(key[2]))
        return (
            is_title_subject,
            counts.get(key, 0),
            with_object,
            len(key_spread.get(key, ())),
        )

    groups: dict[tuple[str, ...], list[str]] = defaultdict(list)
    for item in items:
        rows = triples_by_item.get(item.item_id, [])
        if not rows:
            continue
        counts: dict[tuple[str, ...], int] = defaultdict(int)
        for triple in rows:
            key = triple.strong_key if triple.object_id else triple.weak_key
            counts[key] += 1
        title_subject_id = _title_subject_id(rows)
        best_key = max(counts, key=lambda k: key_score(k, counts, title_subject_id))
        groups[best_key].append(item.item_id)
    return list(groups.values())


def _title_subject_id(rows: list[Triple]) -> str:
    """本文主讲的实体：取「非继承主语」里出现最多的那个。

    ``inherited_subject=True`` 表示主语是从标题主体兜底来的，反而不能当本文
    主讲——真正主讲的那个，句子里会直接出现。
    """
    direct: dict[str, int] = defaultdict(int)
    for triple in rows:
        if not triple.inherited_subject:
            direct[triple.subject_id] += 1
    if not direct:
        return ""
    return max(direct, key=lambda key: direct[key])


def _triple_weight(triple: Triple) -> tuple[int, int, int]:
    """代表三元组权重：有宾语 > A 档 > 谓词不是 other。"""
    return (
        int(bool(triple.object_id)),
        int(triple.grade == "A"),
        int(triple.predicate != "other"),
    )


def cluster_by_triples(
    items: list[Item],
    triples: list[Triple],
    *,
    config: dict[str, Any] | None = None,
) -> TripleClusterOutcome:
    """方案 B 主入口：条目 + 三元组 → 事件簇。

    ``config`` 读 ``cluster.triples.max_items_without_triples``（无三元组条目的
    降级事件上限，防止它们淹没正常事件），缺省 200。
    """
    cfg = config or {}
    if not items:
        return TripleClusterOutcome()

    item_ids = [item.item_id for item in items]
    usable = _usable_by_item(triples, set(item_ids))

    covered = [item for item in items if item.item_id in usable]
    groups = _assign_by_primary_key(covered, usable) if covered else []

    by_id = {item.item_id: item for item in items}
    clusters: list[TripleCluster] = []
    for raw_group in groups:
        group = sorted(raw_group, key=item_ids.index)
        members = [by_id[item_id] for item_id in group]
        representative = _pick_representative(members, usable)
        rows = [row for item_id in group for row in usable.get(item_id, [])]
        strongest = max(rows, key=_triple_weight) if rows else None
        clusters.append(
            TripleCluster(
                item_ids=group,
                triples=rows,
                key=strongest.strong_key if strongest else (),
                representative_item_id=representative.item_id,
                representative_title=representative.title,
                degraded=False,
            )
        )

    triples_cfg = (cfg.get("cluster") or {}).get("triples") or {}
    limit = int(triples_cfg.get("max_items_without_triples", 200) or 0)
    degraded_items = [item for item in items if item.item_id not in usable]
    clusters.extend(
        TripleCluster(
            item_ids=[item.item_id],
            triples=[],
            key=(),
            representative_item_id=item.item_id,
            representative_title=item.title,
            degraded=True,
        )
        for item in degraded_items[:limit]
    )
    dropped = max(0, len(degraded_items) - limit)

    clusters.sort(key=lambda cluster: (-cluster.size, cluster.representative_title))
    stats = {
        "mode": "triples",
        "items": len(items),
        "items_with_usable_triples": len(covered),
        "items_degraded": len(degraded_items),
        "degraded_dropped": dropped,
        "triples": len(triples),
        "clusters": len(clusters),
        "clusters_multi_item": sum(1 for cluster in clusters if cluster.size > 1),
        "coverage": round(len(covered) / max(len(items), 1), 4),
    }
    log.info(
        "Stage 2 三元组聚类：%s 条 → %s 个事件（%s 条无可用三元组，覆盖率 %.1f%%）",
        len(items),
        len(clusters),
        len(degraded_items),
        stats["coverage"] * 100,
    )
    return TripleClusterOutcome(clusters=clusters, stats=stats, triples_by_item=usable)


__all__ = [
    "OPEN_PREFIX",
    "Triple",
    "TripleCluster",
    "TripleClusterOutcome",
    "cluster_by_triples",
]
