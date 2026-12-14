"""事件框架抽取（LLM 路线）的单测：校验、解析、采样一致性、事件挑选。"""

from __future__ import annotations

from ai_news_podcast.business.kg.frames import (
    TITLE_ONLY,
    extract_event_frames,
    locate_quote,
    parse_claims_json,
    select_top_events,
    validate_claim,
)
from ai_news_podcast.business.kg.schema import load_schemas

SCHEMAS = load_schemas()
BODY = "OpenAI 今天发布了 GPT-5.2，定价为每百万 token 1 美元。该模型在三个基准上超过上一代。"
TITLE = "OpenAI 发布 GPT-5.2"


def _evidence() -> dict[str, tuple[str, str]]:
    return {"S1": ("item-1", BODY)}


def _raw(**overrides) -> dict:
    row = {
        "type": "release",
        "subject": "OpenAI",
        "subject_type": "company",
        "predicate": "发布",
        "object": "GPT-5.2",
        "object_type": "product",
        "amount": "",
        "event_time": "",
        "quote": "OpenAI 今天发布了 GPT-5.2，定价为每百万 token 1 美元。",
        "source": "S1",
    }
    row.update(overrides)
    return row


def _validate(row: dict):
    return validate_claim(
        row, date="2026-11-25", event_id="e1", evidence=_evidence(), title=TITLE, schemas=SCHEMAS
    )


def test_valid_claim_keeps_offsets():
    claim, reason = _validate(_raw())
    assert reason == ""
    assert claim is not None
    assert BODY[claim.start : claim.end] == claim.quote
    assert claim.claim_type == "release"
    assert claim.confidence == 1.0


def test_fabricated_quote_is_dropped():
    claim, reason = _validate(_raw(quote="OpenAI 宣布 GPT-5.2 将免费开放。"))
    assert claim is None
    assert reason == "quote_not_found"


def test_title_only_quote_is_dropped():
    claim, reason = _validate(_raw(quote="OpenAI 发布 GPT-5.2"))
    assert claim is None
    assert reason == TITLE_ONLY


def test_quote_with_line_break_still_locates():
    text = "OpenAI 今天\n发布了 GPT-5.2，定价为每百万 token 1 美元。"
    span = locate_quote(text, "OpenAI 今天 发布了 GPT-5.2，定价为每百万 token 1 美元。")
    assert span is not None
    assert text[span[0] : span[1]] == text


def test_unknown_claim_type_is_dropped():
    claim, reason = _validate(_raw(type="震撼发布"))
    assert claim is None
    assert reason == "unknown_claim_type"


def test_entity_type_outside_whitelist_is_dropped():
    claim, reason = _validate(_raw(subject_type="上市公司"))
    assert claim is None
    assert reason == "bad_entity_type"


def test_amount_not_in_quote_is_blanked_but_claim_kept():
    claim, reason = _validate(_raw(amount="999 亿美元"))
    assert reason == ""
    assert claim is not None
    assert claim.amount == ""


def test_short_quote_is_dropped():
    claim, reason = _validate(_raw(quote="GPT-5.2"))
    assert claim is None
    assert reason == "quote_too_short"


def test_parse_json_tolerates_fence_and_prose():
    raw = '好的，结果如下：\n```json\n[{"type":"release"}]\n```\n以上。'
    assert parse_claims_json(raw) == [{"type": "release"}]


def test_parse_json_returns_none_on_garbage():
    assert parse_claims_json("模型今天不太想干活") is None
    assert parse_claims_json(None) is None


def test_parse_json_empty_list_is_not_failure():
    assert parse_claims_json("[]") == []


def _event() -> dict:
    return {
        "event_id": "e1",
        "representative_title": TITLE,
        "summary": "",
        "item_ids": ["item-1"],
        "continuity_id": "c1",
        "source_count": 2,
        "evidence_score": 1.0,
        "labels": {"ai_relevance": "core"},
    }


def test_two_samples_agree_gives_full_confidence():
    payload = '[{"type":"release","subject":"OpenAI","subject_type":"company","object":"GPT-5.2","object_type":"product","quote":"OpenAI 今天发布了 GPT-5.2，定价为每百万 token 1 美元。","source":"S1"}]'
    items = {"item-1": {"item_id": "item-1", "full_text": BODY}}
    result = extract_event_frames(
        _event(), items, lambda _p: payload, date="2026-11-25", schemas=SCHEMAS, samples=2
    )
    assert len(result.claims) == 1
    assert result.claims[0].confidence == 1.0


def test_disagreeing_samples_drop_confidence():
    a = '[{"type":"release","subject":"OpenAI","subject_type":"company","object":"GPT-5.2","object_type":"product","quote":"OpenAI 今天发布了 GPT-5.2，定价为每百万 token 1 美元。","source":"S1"}]'
    b = '[{"type":"pricing","subject":"OpenAI","subject_type":"company","object":"GPT-5.2","object_type":"product","quote":"定价为每百万 token 1 美元","source":"S1"}]'
    responses = iter([a, b])
    items = {"item-1": {"item_id": "item-1", "full_text": BODY}}
    result = extract_event_frames(
        _event(), items, lambda _p: next(responses), date="2026-11-25", schemas=SCHEMAS, samples=2
    )
    assert len(result.claims) == 2
    assert {c.confidence for c in result.claims} == {0.5}


def test_bad_json_is_counted_not_crashed():
    items = {"item-1": {"item_id": "item-1", "full_text": BODY}}
    result = extract_event_frames(
        _event(), items, lambda _p: "不是 JSON", date="2026-11-25", schemas=SCHEMAS, samples=1
    )
    assert result.claims == []
    assert result.drops["bad_json"] == 1


def test_select_top_events_skips_none_and_duplicate_continuity():
    events = [
        {
            "event_id": "a",
            "continuity_id": "c1",
            "source_count": 5,
            "evidence_score": 1.0,
            "labels": {"ai_relevance": "core"},
        },
        {
            "event_id": "b",
            "continuity_id": "c1",
            "source_count": 4,
            "evidence_score": 1.0,
            "labels": {"ai_relevance": "core"},
        },
        {
            "event_id": "c",
            "continuity_id": "c2",
            "source_count": 9,
            "evidence_score": 1.0,
            "labels": {"ai_relevance": "none"},
        },
        {
            "event_id": "d",
            "continuity_id": "c3",
            "source_count": 1,
            "evidence_score": 1.0,
            "labels": {"ai_relevance": "adjacent"},
        },
    ]
    picked = [e["event_id"] for e in select_top_events(events, limit=5)]
    assert picked == ["a", "d"]


NEG_BODY = "Tidal 宣布，自 12 月 9 日起将禁止并移除完全由人工智能生成的音乐作品。"
NEG_QUOTE = "自 12 月 9 日起将禁止并移除完全由人工智能生成的音乐作品"


def _validate_neg(polarity: str):
    row = _raw(
        type="regulation",
        subject="Tidal",
        object="完全由人工智能生成的音乐作品",
        object_type="product",
        quote=NEG_QUOTE,
        polarity=polarity,
    )
    return validate_claim(
        row,
        date="2026-11-25",
        event_id="e2",
        evidence={"S1": ("item-2", NEG_BODY)},
        title="Tidal 禁止 AI 音乐",
        schemas=SCHEMAS,
    )


def test_negated_quote_marked_positive_is_dropped():
    claim, reason = _validate_neg("positive")
    assert claim is None
    assert reason == "polarity_mismatch"


def test_negated_quote_with_negative_polarity_is_kept():
    claim, reason = _validate_neg("negative")
    assert reason == ""
    assert claim is not None
    assert claim.polarity == "negative"
