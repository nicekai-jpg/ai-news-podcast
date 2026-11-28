"""跨日覆盖账本：记录“已选中并播报过”的事件，供 Stage 2/3 做跨日去重。

账本很小（每期 5–8 条），可长期保留在 git：
`data/coverage/ledger.json`。它只记录“已覆盖”的事件，不记录所有抓过的条目。
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ai_news_podcast.business.contracts import canonical_link

# 与 ocean.dedupe 的跨日标题去重阈值保持一致（0.85）。
COVERED_TITLE_THRESHOLD = 0.85


@dataclass
class CoverageEntry:
    event_id: str
    title: str = ""
    links: list[str] = field(default_factory=list)
    subjects: list[str] = field(default_factory=list)
    keywords: list[str] = field(default_factory=list)
    first_covered: str = ""
    last_covered: str = ""
    sequence: int = 1
    continuity_id: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "event_id": self.event_id,
            "title": self.title,
            "links": self.links,
            "subjects": self.subjects,
            "keywords": self.keywords,
            "first_covered": self.first_covered,
            "last_covered": self.last_covered,
            "sequence": self.sequence,
            "continuity_id": self.continuity_id,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CoverageEntry:
        known = set(cls.__dataclass_fields__)
        return cls(**{k: v for k, v in data.items() if k in known})


def load_ledger(path: Path) -> dict[str, Any]:
    """读取账本；不存在返回空结构。"""
    path = Path(path)
    if not path.exists():
        return {"version": 1, "entries": []}
    data = json.loads(path.read_text(encoding="utf-8"))
    data.setdefault("version", 1)
    data.setdefault("entries", [])
    return data


def save_ledger(path: Path, ledger: dict[str, Any]) -> Path:
    """原子写入账本（先写临时文件再替换）。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(ledger, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    tmp.replace(path)
    return path


def is_covered(
    ledger: dict[str, Any], *, links: list[str] | None = None, event_id: str = ""
) -> bool:
    """事件/链接是否已被覆盖。"""
    norm = {canonical_link(u) for u in (links or []) if u}
    for raw in ledger.get("entries") or []:
        entry = CoverageEntry.from_dict(raw)
        if event_id and entry.event_id == event_id:
            return True
        if norm and norm & {canonical_link(u) for u in entry.links if u}:
            return True
    return False


def _is_same_event(existing: CoverageEntry, entry: CoverageEntry) -> bool:
    """判断两条账本记录是否是同一个新闻事件。

    不能只比 ``event_id``：它是「成员条目 id 排序后哈希」，次日多出一条同事件报道
    就会生成新的 event_id，同一个事件会在账本里堆成很多条（链接匹配永远对不上）。
    这里按「链接交集」和「标题高度相似」兜一层。
    """
    if existing.event_id == entry.event_id:
        return True
    existing_links = {canonical_link(link) for link in existing.links if link}
    new_links = {canonical_link(link) for link in entry.links if link}
    if existing_links & new_links:
        return True
    if entry.continuity_id and existing.continuity_id == entry.continuity_id:
        return True
    if existing.title and entry.title:
        from difflib import SequenceMatcher

        ratio = SequenceMatcher(None, existing.title, entry.title).ratio()
        if ratio >= COVERED_TITLE_THRESHOLD:
            return True
    return False


def append_entry(ledger: dict[str, Any], entry: CoverageEntry) -> dict[str, Any]:
    """幂等追加：同一事件只保留一条，重复出现时更新 last_covered/sequence。"""
    entries = ledger.setdefault("entries", [])
    for raw in entries:
        existing = CoverageEntry.from_dict(raw)
        if _is_same_event(existing, entry):
            existing.last_covered = entry.last_covered or existing.last_covered
            existing.sequence = max(existing.sequence, entry.sequence)
            # 链接/主体取并集，避免后来的报道把先前链接挤掉
            if entry.links:
                existing.links = sorted(
                    {canonical_link(link) for link in [*existing.links, *entry.links] if link}
                )
            raw.update(existing.to_dict())
            return ledger
    entries.append(entry.to_dict())
    return ledger
