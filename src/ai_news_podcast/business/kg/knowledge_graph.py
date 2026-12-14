"""知识图谱：把「实体 / 事件 / 关系」三类节点与边组装成一张可增量累积的图。

**为什么要建这张图**（2026-12-01 实测数据支撑）：

一天 485 条新闻，用 ``labels.subjects`` 能拿到 237 条可被实体串联（49%），
17 天累计 10,443 条新闻里 3,717 条能连上；共现对全是真实关系
（黄仁勋+英伟达 725 篇、Anthropic+OpenAI 311 篇、AMD+英伟达 108 篇）。
公司间关系边 17 天累计 487 条、去重 168 条，其中 91 条被 ≥2 天重复提及。

**三类边**（按可靠性从高到低）：

| 边 | 来源 | 可靠性 | 用途 |
|---|---|---|---|
| 实体—事件（提及） | 每条新闻的 ``labels.subjects`` | 高，几乎全量 | 同一实体的新闻串成线索 |
| 实体—实体（关系） | ``entity_relations`` 只取 high | 中高，需多次印证 | 谁和谁有合作关系/竞争关系 |
| 实体—实体（共现） | 同篇出现 | 中，半数只出现 1-2 次 | 补充弱关联 |

**增量存储**：图按天累积，存在 ``data/graph/``：

    data/graph/nodes.json    实体节点（全量，几百个）
    data/graph/edges.jsonl   边（按天追加，滚动保留）
    data/graph/manifest.json 构建统计

节点全量保留（只有几百个），边滚动保留 N 天（默认 90），更早的只留聚合计数。
"""

from __future__ import annotations

import json
import logging
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)

DEFAULT_RETENTION_DAYS = 90

# 边的类型
EDGE_MENTION = "mention"  # 实体 → 事件
EDGE_RELATION = "relation"  # 实体 → 实体（有语义）
EDGE_COOCCUR = "cooccur"  # 实体 → 实体（同篇出现）


@dataclass(frozen=True)
class GraphNode:
    """一个实体节点。"""

    node_id: str
    name: str
    kind: str = "company"  # company / product / person / org
    first_seen: str = ""
    last_seen: str = ""
    mentions: int = 0  # 累计被提及次数

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.node_id,
            "name": self.name,
            "kind": self.kind,
            "first_seen": self.first_seen,
            "last_seen": self.last_seen,
            "mentions": self.mentions,
        }

    @classmethod
    def from_dict(cls, row: dict[str, Any]) -> GraphNode:
        return cls(
            node_id=str(row.get("id") or ""),
            name=str(row.get("name") or ""),
            kind=str(row.get("kind") or "company"),
            first_seen=str(row.get("first_seen") or ""),
            last_seen=str(row.get("last_seen") or ""),
            mentions=int(row.get("mentions") or 0),
        )


def _earliest(left: str, right: str) -> str:
    values = [value for value in (left, right) if value]
    return min(values) if values else ""


_MAX_EDGE_ITEMS = 5


def _merge_items(items: tuple[str, ...], item_id: str) -> tuple[str, ...]:
    """证据条目 id 保序去重，只留最近 5 个——一条边不该无限长。"""
    if not item_id:
        return items
    merged: list[str] = []
    for value in (*items, item_id):
        if value and value not in merged:
            merged.append(value)
    return tuple(merged[-_MAX_EDGE_ITEMS:])


def _merge_confidence(old: str, new: str) -> str:
    if "high" in (old, new):
        return "high"
    return old or new


def _merge_day(days: tuple[str, ...], day: str) -> tuple[str, ...]:
    """把 day 并入记录；同一天重复加不涨天数。"""
    if not day or day in days:
        return days
    return tuple(sorted((*days, day)))


@dataclass(frozen=True)
class GraphEdge:
    """一条边。``day`` 用于滚动保留，``count`` 用于多次印证。"""

    edge_type: str
    head_id: str
    tail_id: str
    day: str = ""
    relation: str = ""
    event_id: str = ""
    count: int = 1
    days: tuple[str, ...] = ()  # 出现过哪些天；旧图为空时回退用 count
    items: tuple[str, ...] = ()  # 证据条目 id（最多 5 个）
    evidence: str = ""  # 第一条证据片段，用来回答「凭什么」
    confidence: str = ""  # high / medium（关系边）
    first_seen: str = ""  # 最早一条证据的报道时间
    last_seen: str = ""  # 最近一次出现的日期

    @property
    def key(self) -> tuple[str, str, str, str]:
        return (self.edge_type, self.head_id, self.tail_id, self.relation)

    def to_dict(self) -> dict[str, Any]:
        payload = {
            "type": self.edge_type,
            "head": self.head_id,
            "tail": self.tail_id,
            "day": self.day,
            "count": self.count,
        }
        if self.relation:
            payload["relation"] = self.relation
        if self.event_id:
            payload["event_id"] = self.event_id
        if self.days:
            payload["days"] = list(self.days)
        if self.items:
            payload["items"] = list(self.items)
        if self.evidence:
            payload["evidence"] = self.evidence
        if self.confidence:
            payload["confidence"] = self.confidence
        if self.first_seen:
            payload["first_seen"] = self.first_seen
        if self.last_seen:
            payload["last_seen"] = self.last_seen
        return payload

    @classmethod
    def from_dict(cls, row: dict[str, Any]) -> GraphEdge:
        return cls(
            edge_type=str(row.get("type") or ""),
            head_id=str(row.get("head") or ""),
            tail_id=str(row.get("tail") or ""),
            day=str(row.get("day") or ""),
            relation=str(row.get("relation") or ""),
            event_id=str(row.get("event_id") or ""),
            count=int(row.get("count") or 1),
            days=tuple(str(day) for day in row.get("days") or ()),
            items=tuple(str(item) for item in row.get("items") or ()),
            evidence=str(row.get("evidence") or ""),
            confidence=str(row.get("confidence") or ""),
            first_seen=str(row.get("first_seen") or ""),
            last_seen=str(row.get("last_seen") or ""),
        )


def _add_object_nodes(
    graph: KnowledgeGraph,
    event: dict[str, Any],
    event_id: str,
    nodes: list[tuple[str, str, str]],
    object_defs: Iterable[dict[str, Any]],
    *,
    day: str,
) -> None:
    """把对象词典命中的真实产品/模型挂到事件上，并与主体实体连低权重关系边。"""
    text = f"{event.get('representative_title') or ''} {event.get('summary') or ''}".lower()
    for definition in object_defs:
        name = str(definition.get("name") or "")
        aliases = [name] + [str(a) for a in definition.get("aliases") or []]
        if not any(str(a).lower() in text for a in aliases if a):
            continue
        object_id = f"obj:{definition.get('id') or name.lower()}"
        graph.add_mention(
            object_id, name, event_id, day=day, kind=str(definition.get("type") or "product")
        )
        for subject_id, subject_name, _ in nodes:
            graph.add_relation(object_id, name, subject_id, subject_name, "product_of", day=day)


def _add_taxonomy_nodes(
    graph: KnowledgeGraph,
    event_id: str,
    labels: dict[str, Any],
    *,
    day: str,
) -> None:
    """实验开关：tech_stack/topics 词表节点，只连事件与低权重关系边。"""
    for field_name in TAXONOMY_FIELDS:
        for value in labels.get(field_name) or []:
            name = str(value).strip()
            if not name:
                continue
            tax_id = f"{TAXONOMY_PREFIX}{field_name}:{name.lower()}"
            graph.add_mention(tax_id, name, event_id, day=day, kind="tech")
            for subject in labels.get("subjects") or []:
                subject_id = str(subject.get("id") or "")
                if subject_id:
                    graph.add_relation(
                        tax_id,
                        name,
                        subject_id,
                        str(subject.get("name") or subject_id),
                        "tech_context",
                        day=day,
                    )


@dataclass
class KnowledgeGraph:
    """一张可以增量喂数据的图。"""

    nodes: dict[str, GraphNode] = field(default_factory=dict)
    edges: dict[tuple[str, str, str, str], GraphEdge] = field(default_factory=dict)
    days: set[str] = field(default_factory=set)

    # ---- 增量写入 ----

    def add_mention(
        self,
        node_id: str,
        name: str,
        event_id: str,
        *,
        day: str,
        kind: str = "company",
    ) -> None:
        """实体 → 事件：这条新闻提到了这个实体。"""
        if not node_id:
            return
        self._touch_node(node_id, name, day, kind)
        key = (EDGE_MENTION, node_id, event_id, "")
        existing = self.edges.get(key)
        self.edges[key] = GraphEdge(
            edge_type=EDGE_MENTION,
            head_id=node_id,
            tail_id=event_id,
            day=day,
            event_id=event_id,
            count=(existing.count + 1) if existing else 1,
        )

    def add_relation(
        self,
        head_id: str,
        head_name: str,
        tail_id: str,
        tail_name: str,
        relation: str,
        *,
        day: str,
        item_id: str = "",
        evidence: str = "",
        confidence: str = "",
        published_at: str = "",
    ) -> None:
        """实体 ⇄ 实体：一条有语义的关系边。多次提及会累加 count（用于印证）。"""
        if not head_id or not tail_id or head_id == tail_id:
            return
        self._touch_node(head_id, head_name, day)
        self._touch_node(tail_id, tail_name, day)
        key = (EDGE_RELATION, head_id, tail_id, relation)
        existing = self.edges.get(key)
        self.edges[key] = GraphEdge(
            edge_type=EDGE_RELATION,
            head_id=head_id,
            tail_id=tail_id,
            day=day,
            relation=relation,
            count=(existing.count + 1) if existing else 1,
            days=_merge_day(existing.days if existing else (), day),
            items=_merge_items(existing.items if existing else (), item_id),
            evidence=(existing.evidence if existing and existing.evidence else evidence),
            confidence=_merge_confidence(existing.confidence if existing else "", confidence),
            first_seen=_earliest(existing.first_seen if existing else "", published_at or day),
            last_seen=max(existing.last_seen if existing else "", day),
        )

    def add_cooccur(self, a_id: str, a_name: str, b_id: str, b_name: str, *, day: str) -> None:
        """实体 ⇄ 实体：同一篇新闻里出现。无方向，按 id 排序归一。"""
        if not a_id or not b_id or a_id == b_id:
            return
        left, right = sorted([(a_id, a_name), (b_id, b_name)])
        self._touch_node(left[0], left[1], day)
        self._touch_node(right[0], right[1], day)
        key = (EDGE_COOCCUR, left[0], right[0], "")
        existing = self.edges.get(key)
        self.edges[key] = GraphEdge(
            edge_type=EDGE_COOCCUR,
            head_id=left[0],
            tail_id=right[0],
            day=day,
            count=(existing.count + 1) if existing else 1,
            days=_merge_day(existing.days if existing else (), day),
        )

    def _touch_node(self, node_id: str, name: str, day: str, kind: str = "company") -> None:
        existing = self.nodes.get(node_id)
        if existing is None:
            self.nodes[node_id] = GraphNode(
                node_id=node_id,
                name=name or node_id,
                kind=kind,
                first_seen=day,
                last_seen=day,
                mentions=1,
            )
            return
        self.nodes[node_id] = GraphNode(
            node_id=existing.node_id,
            name=existing.name or name,
            kind=existing.kind or kind,
            first_seen=existing.first_seen or day,
            last_seen=max(existing.last_seen, day) if existing.last_seen else day,
            mentions=existing.mentions + 1,
        )

    # ---- 查询（给 S3 用） ----

    def degree(self, node_id: str) -> int:
        """节点度：有多少条边连着它（只看 mention 边，即被多少条新闻提到）。"""
        return sum(1 for edge in self.edges.values() if edge.head_id == node_id)

    def centrality(self, top_k: int = 20) -> list[tuple[str, int]]:
        """按提及次数排序的实体（方向 3：排序信号）。"""
        rows = sorted(self.nodes.values(), key=lambda node: -node.mentions)
        return [(node.node_id, node.mentions) for node in rows[:top_k]]

    def events_of(self, node_id: str) -> list[str]:
        """某个实体涉及的所有事件（方向 1：串线索）。"""
        return [
            edge.tail_id
            for edge in self.edges.values()
            if edge.edge_type == EDGE_MENTION and edge.head_id == node_id
        ]

    def edges_for_entity(
        self,
        node_id: str,
        *,
        edge_types: tuple[str, ...] = (EDGE_RELATION,),
        since: str = "",
    ) -> list[GraphEdge]:
        """某个实体相关的边，按 first_seen 升序。自环与无 id 直接略过。"""
        rows = [
            edge
            for edge in self.edges.values()
            if edge.edge_type in edge_types
            and node_id in (edge.head_id, edge.tail_id)
            and (not since or (edge.first_seen or edge.last_seen or edge.day) >= since)
        ]
        rows.sort(key=lambda edge: (edge.first_seen or edge.day or "", edge.head_id, edge.tail_id))
        return rows

    def confirmed_relations(self, min_count: int = 2) -> list[GraphEdge]:
        """被多次印证的关系边（方向 2：发现关联）。"""
        return [
            edge
            for edge in self.edges.values()
            if edge.edge_type == EDGE_RELATION and edge.count >= min_count
        ]

    # ---- 持久化 ----

    def to_nodes_payload(self) -> list[dict[str, Any]]:
        return [node.to_dict() for node in sorted(self.nodes.values(), key=lambda n: n.node_id)]

    def to_edges_payload(self) -> list[dict[str, Any]]:
        return [edge.to_dict() for edge in sorted(self.edges.values(), key=lambda e: e.key)]

    def prune(self, keep_days: int, today: str) -> int:
        """滚动保留：删掉早于 ``today - keep_days`` 的边。返回删除条数。

        节点不删（只有几百个）。mention 边跟着事件走，删掉即等于那只保留近期线索。
        """
        if keep_days <= 0:
            return 0
        cutoff = _shift_date(today, -keep_days)
        if not cutoff:
            return 0
        stale = [key for key, edge in self.edges.items() if edge.day and edge.day < cutoff]
        for key in stale:
            del self.edges[key]
        return len(stale)


def _shift_date(date_str: str, delta_days: int) -> str:
    try:
        base = datetime.strptime(date_str[:10], "%Y-%m-%d").replace(tzinfo=UTC)
    except ValueError:
        return ""
    return (base + timedelta(days=delta_days)).strftime("%Y-%m-%d")


TAXONOMY_PREFIX = "tax:"
TAXONOMY_FIELDS = ("tech_stack", "topics")


def build_day_graph(
    events: Iterable[dict[str, Any]],
    *,
    relations: Iterable[dict[str, Any]] = (),
    day: str,
    include_taxonomy: bool = False,
    object_defs: Iterable[dict[str, Any]] = (),
) -> KnowledgeGraph:
    """把一天的事件 + 关系组装成一张增量图。

    ``events`` 是 ``events.json`` 的字典行（需要有 ``event_id`` 与 ``labels.subjects``）；
    ``relations`` 是 ``entity_relations.EntityRelation.to_dict()`` 的行。

    ``include_taxonomy`` 是实验开关（默认关，生产行为不变）：把受控词表的
    ``tech_stack`` / ``topics`` 也做成节点，让技术类新闻在实体图上有传播路径。
    节点 id 统一带 ``tax:`` 前缀，便于推荐层排除其参与播种（词表节点出现率极高，
    当种子会霸榜）。tax 节点只与事件挂 mention 边、与主体实体挂一条低权重关系边，
    不参与同篇共现，避免把图连成完全图。
    """
    graph = KnowledgeGraph()
    graph.days.add(day)

    for event in events:
        event_id = str(event.get("event_id") or "")
        if not event_id:
            continue
        labels = event.get("labels") or {}
        subjects = labels.get("subjects") or []
        nodes: list[tuple[str, str, str]] = []
        for subject in subjects:
            node_id = str(subject.get("id") or "")
            name = str(subject.get("name") or "")
            if not node_id:
                continue
            nodes.append((node_id, name, str(subject.get("type") or "company")))
            graph.add_mention(
                node_id, name, event_id, day=day, kind=str(subject.get("type") or "company")
            )
        if object_defs:
            _add_object_nodes(graph, event, event_id, nodes, object_defs, day=day)
        if include_taxonomy:
            _add_taxonomy_nodes(graph, event_id, labels, day=day)
        # 同篇共现：两两连边
        for index, left in enumerate(nodes):
            for right in nodes[index + 1 :]:
                graph.add_cooccur(left[0], left[1], right[0], right[1], day=day)

    for row in relations:
        head = row.get("head") or {}
        tail = row.get("tail") or {}
        graph.add_relation(
            str(head.get("id") or ""),
            str(head.get("name") or ""),
            str(tail.get("id") or ""),
            str(tail.get("name") or ""),
            str(row.get("relation") or ""),
            day=day,
            item_id=str(row.get("item_id") or ""),
            evidence=str(row.get("evidence") or ""),
            confidence=str(row.get("confidence") or ""),
            published_at=str(row.get("published_at") or ""),
        )
    return graph


# ---- 读写 ----


def graph_dir(data_dir: str | Path) -> Path:
    return Path(data_dir) / "graph"


def edge_status(edge: GraphEdge, *, today: str, max_age_days: int = 7) -> str:
    """活跃 / 沉寂。只按「最近一次出现」算，**不推断真值失效**。

    没有函数依赖约束（一个公司可以同时有多个合作方），所以「新关系出现」不能自动
    判旧关系失效；这里只回答「这条边最近还见得到吗」。
    """
    last = (edge.last_seen or edge.day or "")[:10]
    if not last or not today:
        return "unknown"
    try:
        delta = (date.fromisoformat(today[:10]) - date.fromisoformat(last)).days
    except ValueError:
        return "unknown"
    return "active" if delta <= max_age_days else "dormant"


def load_graph(data_dir: str | Path) -> KnowledgeGraph:
    """读已有图；不存在返回空图（首跑）。"""
    root = graph_dir(data_dir)
    graph = KnowledgeGraph()
    nodes_path = root / "nodes.json"
    if nodes_path.is_file():
        try:
            for row in json.loads(nodes_path.read_text(encoding="utf-8")):
                node = GraphNode.from_dict(row)
                if node.node_id:
                    graph.nodes[node.node_id] = node
        except (OSError, json.JSONDecodeError) as exc:
            log.warning("图节点读取失败，从空图开始：%s", exc)
    edges_path = root / "edges.jsonl"
    if edges_path.is_file():
        try:
            with edges_path.open(encoding="utf-8") as fh:
                for raw_line in fh:
                    line = raw_line.strip()
                    if not line:
                        continue
                    edge = GraphEdge.from_dict(json.loads(line))
                    if edge.head_id:
                        graph.edges[edge.key] = edge
                        if edge.day:
                            graph.days.add(edge.day)
        except (OSError, json.JSONDecodeError) as exc:
            log.warning("图边读取失败，跳过：%s", exc)
    return graph


def save_graph(data_dir: str | Path, graph: KnowledgeGraph) -> dict[str, Any]:
    """落盘，返回统计（写进 manifest，便于审计）。"""
    root = graph_dir(data_dir)
    root.mkdir(parents=True, exist_ok=True)
    (root / "nodes.json").write_text(
        json.dumps(graph.to_nodes_payload(), ensure_ascii=False, indent=2), encoding="utf-8"
    )
    with (root / "edges.jsonl").open("w", encoding="utf-8") as fh:
        for edge in graph.to_edges_payload():
            fh.write(json.dumps(edge, ensure_ascii=False) + "\n")
    stats = edge_stats(graph)
    (root / "manifest.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return stats


def edge_stats(graph: KnowledgeGraph) -> dict[str, Any]:
    """图的统计：节点数、各类边数、度数分布。"""
    by_type = Counter(edge.edge_type for edge in graph.edges.values())
    confirmed = sum(
        1 for edge in graph.edges.values() if edge.edge_type == EDGE_RELATION and edge.count >= 2
    )
    degrees = [node.mentions for node in graph.nodes.values()]
    return {
        "nodes": len(graph.nodes),
        "edges": len(graph.edges),
        "edges_by_type": dict(by_type),
        "relations_confirmed": confirmed,
        "days": len(graph.days),
        "degree_max": max(degrees) if degrees else 0,
        "degree_median": sorted(degrees)[len(degrees) // 2] if degrees else 0,
        "top_entities": [
            {"id": node.node_id, "name": node.name, "mentions": node.mentions}
            for node in sorted(graph.nodes.values(), key=lambda n: -n.mentions)[:15]
        ],
    }


def merge_day_graph(
    data_dir: str | Path, day_graph: KnowledgeGraph, *, keep_days: int, today: str
) -> dict[str, Any]:
    """把一天的图并进库里的图，滚动保留后落盘。"""
    graph = load_graph(data_dir)
    for node_id, node in day_graph.nodes.items():
        existing = graph.nodes.get(node_id)
        if existing is None:
            graph.nodes[node_id] = node
        else:
            graph.nodes[node_id] = GraphNode(
                node_id=existing.node_id,
                name=existing.name or node.name,
                kind=existing.kind or node.kind,
                first_seen=existing.first_seen or node.first_seen,
                last_seen=max(existing.last_seen, node.last_seen),
                mentions=existing.mentions + node.mentions,
            )
    for key, edge in day_graph.edges.items():
        existing = graph.edges.get(key)
        if existing is None:
            graph.edges[key] = edge
        else:
            graph.edges[key] = GraphEdge(
                edge_type=edge.edge_type,
                head_id=edge.head_id,
                tail_id=edge.tail_id,
                day=max(existing.day, edge.day),
                relation=edge.relation or existing.relation,
                event_id=edge.event_id or existing.event_id,
                count=existing.count + edge.count,
            )
    graph.days |= day_graph.days
    pruned = graph.prune(keep_days, today)
    stats = save_graph(data_dir, graph)
    stats["pruned_edges"] = pruned
    return stats


__all__ = [
    "DEFAULT_RETENTION_DAYS",
    "EDGE_COOCCUR",
    "EDGE_MENTION",
    "EDGE_RELATION",
    "GraphEdge",
    "GraphNode",
    "KnowledgeGraph",
    "build_day_graph",
    "edge_stats",
    "graph_dir",
    "load_graph",
    "merge_day_graph",
    "save_graph",
]
