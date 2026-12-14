"""B 档主语守卫：词表外主语必须在标题里出现，否则不是「这个事件的实体」。"""

from __future__ import annotations

from ai_news_podcast.business.kg.grade import grade
from ai_news_podcast.business.kg.types import FactCandidate, SlotValue


def _candidate(subject: str, *, entity_id: str = "") -> FactCandidate:
    return FactCandidate(
        clause=f"{subject} 发布了新产品",
        subject=SlotValue(name=subject, text=subject, entity_id=entity_id, kind="other"),
        relation="release",
        relation_raw="发布",
        slots={"object": SlotValue(name="新产品", text="新产品")},
    )


def test_open_subject_off_title_is_dropped() -> None:
    quality, reasons = grade(
        _candidate("that"), article_subject_text="OpenAI", title="OpenAI 发布新模型"
    )
    assert quality == "C"
    assert "subject_off_title" in reasons


def test_open_subject_in_title_survives_as_b() -> None:
    quality, reasons = grade(
        _candidate("OceanBase"), article_subject_text="OceanBase", title="OceanBase 发布 OceanLake"
    )
    assert quality == "B"
    assert "subject_open" in reasons


def test_lexicon_subject_unaffected_by_title_gate() -> None:
    quality, _ = grade(
        _candidate("英伟达", entity_id="nvidia"),
        article_subject_text="英伟达",
        title="英伟达发布新卡",
    )
    assert quality in ("A", "B")
