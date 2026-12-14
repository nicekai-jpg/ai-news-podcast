"""跨期线索：把关系图里的边渲染成「单篇文章看不到」的背景句，供 S4 参考。

只回答三件事：这条关系**什么时候**首次出现、被**几篇**报道印证过、现在还活跃吗。
不推断真值，也不提供新事实——prompt 里会明写「不是事实来源」。
"""

from __future__ import annotations

from datetime import date, timedelta
from typing import Any

from ai_news_podcast.business.kg.knowledge_graph import EDGE_RELATION, KnowledgeGraph, edge_status
from ai_news_podcast.business.kg.relations import CANONICAL_LABELS

# 关系边自己的一套谓词（公司⇄公司），与事实卡的 21 类不完全重合
EDGE_RELATION_ZH = {
    "investment": "投资",
    "competition": "竞争",
    "licensing": "授权",
    "supply": "供应",
    "personnel": "人事变动",
    "legal": "诉讼",
}


def _event_subjects(event: Any) -> list[dict[str, Any]]:
    subjects = [s for s in (event.labels.subjects or []) if s.get("id")]
    primary = [s for s in subjects if s.get("primary")]
    return (primary or subjects)[:2]


def _days_before(first_seen: str, today: str) -> int | None:
    try:
        return (date.fromisoformat(today[:10]) - date.fromisoformat(first_seen[:10])).days
    except ValueError:
        return None


def build_timeline_lines(
    event: Any,
    graph: KnowledgeGraph,
    *,
    today: str,
    window_days: int = 30,
    max_lines: int = 3,
) -> list[str]:
    """按事件主语查近 N 天的关系边，渲染成短句；没有就返回空列表。"""
    since = (date.fromisoformat(today[:10]) - timedelta(days=window_days)).isoformat()
    lines: list[str] = []
    seen: set[tuple[str, str]] = set()
    for subject in _event_subjects(event):
        for edge in graph.edges_for_entity(
            str(subject["id"]), edge_types=(EDGE_RELATION,), since=since
        ):
            other = edge.tail_id if edge.head_id == subject["id"] else edge.head_id
            key = (str(subject["id"]), other)
            if key in seen:
                continue
            seen.add(key)
            relation = EDGE_RELATION_ZH.get(
                edge.relation, CANONICAL_LABELS.get(edge.relation, edge.relation)
            )
            first = edge.first_seen or edge.day or ""
            gap = _days_before(first, today)
            when = f"首见于 {first[:10]}" + (f"（比本事件早 {gap} 天）" if gap and gap > 0 else "")
            status = edge_status(edge, today=today, max_age_days=7)
            status_zh = {
                "active": "当前仍活跃",
                "dormant": "近一周无新报道",
                "unknown": "时间未知",
            }[status]
            lines.append(
                f"{subject.get('name') or subject['id']} ↔ {other}：{relation}，{when}，"
                f"已有 {edge.count} 篇报道提及，{status_zh}"
            )
            if len(lines) >= max_lines:
                return lines
    return lines


__all__ = ["build_timeline_lines"]
