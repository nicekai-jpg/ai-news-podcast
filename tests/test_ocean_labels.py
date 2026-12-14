"""Stage 2 规则标注：词典命中、多标签、新增 6 标签、生命周期。"""

from __future__ import annotations

from ai_news_podcast.business.ocean.labels import (
    LabeledItem,
    infer_lifecycle,
    label_text,
    merge_labels,
)
from tests.test_ocean_support import make_item, ocean_config, ocean_lexicon


def _label(title: str, summary: str = "", full_text: str = "") -> LabeledItem:
    return label_text(
        title,
        summary,
        full_text,
        lexicon=ocean_lexicon(),
        config=ocean_config(),
    )


class TestSubjects:
    def test_company_and_weight(self) -> None:
        labeled = _label("OpenAI 与 DeepSeek 同日发布新模型")
        ids = {subject["id"] for subject in labeled.labels.subjects}
        assert {"openai", "deepseek"} <= ids
        openai = next(s for s in labeled.labels.subjects if s["id"] == "openai")
        assert openai["weight"] == 1.0
        assert 0.0 <= openai["confidence"] <= 1.0

    def test_ambiguous_entity_needs_tech_context(self) -> None:
        apple_with_context = _label("苹果发布 M5 芯片，性能大幅提升")
        apple_without_context = _label("苹果价格上涨 20%")
        assert "apple" in {s["id"] for s in apple_with_context.labels.subjects}
        assert "apple" not in {s["id"] for s in apple_without_context.labels.subjects}

    def test_person_entity(self) -> None:
        labeled = _label("马斯克宣布 xAI 将开源新模型")
        ids = {subject["id"] for subject in labeled.labels.subjects}
        assert "elon_musk" in ids

    def test_entity_keys_include_objects(self) -> None:
        labeled = _label("OpenAI 发布 GPT-5.1 模型")
        assert {"openai", "gpt-5.1"} <= set(labeled.entity_keys)


class TestDimensions:
    def test_object_type_and_tech_stack(self) -> None:
        labeled = _label("OpenAI 发布 GPT-5 多模态模型，支持 Agent 能力")
        assert "model" in labeled.labels.object_type
        assert {"llm", "multimodal", "agent"} <= set(labeled.labels.tech_stack)

    def test_actions_are_multi_label_with_primary(self) -> None:
        labeled = _label("OpenAI 发布并开源 GPT-5 模型")
        assert {"release", "open_source"} <= set(labeled.labels.actions)
        assert labeled.labels.primary_action == "release"

    def test_priority_picks_primary_action(self) -> None:
        labeled = _label("OpenAI 遭起诉后又发布新模型")
        assert "lawsuit" in labeled.labels.actions
        assert "release" in labeled.labels.actions
        assert labeled.labels.primary_action == "lawsuit"

    def test_regions_explicit_and_headquarters(self) -> None:
        explicit = _label("OpenAI 在美国发布 GPT-5")
        assert "usa" in explicit.labels.regions
        inferred = _label("DeepSeek 发布新模型")
        assert "china" in inferred.labels.regions

    def test_topics(self) -> None:
        labeled = _label("OpenAI 完成 100 亿美元融资，估值创新高")
        assert "capital" in labeled.labels.topics
        assert labeled.labels.primary_topic == "capital"

    def test_novelty_numbers(self) -> None:
        labeled = _label("OpenAI 发布 GPT-5.1，性能提升 30%，融资 10 亿美元，2026-11-09")
        kinds = {number["type"] for number in labeled.labels.novelty_numbers}
        assert {"version", "percent", "money", "date"} <= kinds
        values = {number["value"] for number in labeled.labels.novelty_numbers}
        assert "gpt-5.1" in values

    def test_narrative_angles(self) -> None:
        labeled = _label("OpenAI 首次发布史上最大的模型，引发争议")
        angles = set(labeled.labels.narrative_angle)
        assert {"first", "record", "conflict"} <= angles

    def test_audience_personas(self) -> None:
        developer = _label("开源 Agent 框架，开发者可通过 API 调用")
        investor = _label("该公司完成 10 亿美元融资，估值翻倍")
        assert "developer" in developer.labels.audience_persona
        assert "investor" in investor.labels.audience_persona

    def test_sensitivity(self) -> None:
        labeled = _label("OpenAI 服务发生宕机事故，监管机构已介入调查")
        assert {"accident", "regulation"} <= set(labeled.labels.sensitivity)

    def test_quote_availability(self) -> None:
        quoted = _label("官方声明称：“我们会继续投入安全研究”")
        plain = _label("某公司发布新模型")
        assert quoted.labels.quote_availability is True
        assert plain.labels.quote_availability is False

    def test_confidence_metadata(self) -> None:
        labeled = _label("OpenAI 发布 GPT-5")
        assert labeled.labels.method == "rule"
        assert labeled.labels.confidence["subjects"] > 0
        assert "evidence_tier" in labeled.labels.confidence

    def test_empty_text_still_valid(self) -> None:
        labeled = _label("")
        assert labeled.labels.subjects == []
        assert labeled.labels.actions == []
        assert labeled.keywords == ()


class TestMergeLabels:
    def test_union_and_primary_vote(self) -> None:
        first = _label("OpenAI 发布 GPT-5 模型")
        second = _label("OpenAI 发布 GPT-5 模型，并开源权重")
        merged = merge_labels([first, second], evidence_tier="strong", config=ocean_config())
        assert {"release", "open_source"} <= set(merged.actions)
        assert merged.primary_action == "release"
        assert merged.evidence_tier == "strong"
        assert merged.confidence["evidence_tier"] > 0
        assert merged.quote_availability is False

    def test_subject_union_dedup(self) -> None:
        first = _label("OpenAI 发布新模型")
        second = _label("DeepSeek 发布新模型")
        merged = merge_labels([first, second], evidence_tier="weak", config=ocean_config())
        ids = [subject["id"] for subject in merged.subjects]
        assert ids.count("openai") == 1
        assert "deepseek" in ids

    def test_empty_members(self) -> None:
        merged = merge_labels([], evidence_tier="rumor", config=ocean_config())
        assert merged.evidence_tier == "rumor"
        assert merged.actions == []


class TestLifecycle:
    def test_burst(self) -> None:
        assert (
            infer_lifecycle(sequence=1, source_count=4, is_update=False, age_days=0, gap_days=0)
            == "burst"
        )

    def test_evolving(self) -> None:
        assert (
            infer_lifecycle(sequence=2, source_count=2, is_update=True, age_days=1, gap_days=1)
            == "evolving"
        )

    def test_long_tail(self) -> None:
        assert (
            infer_lifecycle(sequence=3, source_count=2, is_update=True, age_days=9, gap_days=1)
            == "long_tail"
        )

    def test_fading(self) -> None:
        assert (
            infer_lifecycle(sequence=2, source_count=1, is_update=False, age_days=10, gap_days=4)
            == "fading"
        )

    def test_unknown_small_new_event(self) -> None:
        assert (
            infer_lifecycle(sequence=1, source_count=1, is_update=False, age_days=0, gap_days=0)
            == "unknown"
        )


class TestItemLabeling:
    def test_label_item_from_contracts_item(self) -> None:
        item = make_item(
            title="OpenAI 发布 GPT-5 模型",
            summary="OpenAI 推出新模型。",
            full_text="OpenAI 今日发布 GPT-5 模型，支持多模态。",
            category="official",
        )
        from ai_news_podcast.business.ocean.labels import label_item

        labeled = label_item(item, ocean_lexicon(), ocean_config())
        assert labeled.labels.subjects[0]["id"] == "openai"
        assert "model" in labeled.labels.object_type
        assert labeled.entity_keys


class TestLabelMetadata:
    def test_label_text_has_evidence_confidence_method(self) -> None:
        labeled = _label("OpenAI 发布新模型，支持 Agent")
        labels = labeled.labels
        assert labels.taxonomy_version == 1
        assert labels.label_method["ai_relevance"] == "rule"
        assert labels.label_confidence["ai_relevance"] > 0
        assert labels.label_evidence["ai_relevance"]

    def test_merge_marks_hybrid_when_methods_differ(self) -> None:
        first = _label("OpenAI 发布新模型")
        second = _label("Anthropic 发布 Claude 新版本")
        second.labels.label_method["ai_relevance"] = "llm"
        merged = merge_labels([first, second], config=ocean_config())
        assert merged.label_method["ai_relevance"] == "hybrid"
        assert (
            merged.label_confidence["ai_relevance"] >= first.labels.label_confidence["ai_relevance"]
        )


class TestIndustry:
    def test_industry_id_from_taxonomy(self) -> None:
        labeled = _label("某车企宣布停产")
        assert labeled.labels.industry == "automotive"
        assert labeled.labels.industry_evidence
        assert labeled.labels.label_confidence["industry"] > 0

    def test_unknown_industry_for_generic_text(self) -> None:
        labeled = _label("公司发布季度公告")
        assert labeled.labels.industry == "unknown"


class TestExpandedDictionaries:
    def test_personnel_action(self) -> None:
        labeled = _label("公司任命新的 CTO，原负责人离职")
        assert "personnel" in labeled.labels.actions

    def test_video_tech(self) -> None:
        labeled = _label("新模型支持文生视频与视频编辑")
        assert "video" in labeled.labels.tech_stack

    def test_howto_narrative(self) -> None:
        labeled = _label("教程：如何使用新的 Agent 框架")
        assert "howto" in labeled.labels.narrative_angle

    def test_hardware_topic(self) -> None:
        labeled = _label("新款 GPU 服务器开始出货")
        assert "hardware" in labeled.labels.topics


def test_industry_falls_back_to_entity_mapping() -> None:
    labeled = _label("OpenAI 发布新模型")
    assert labeled.labels.industry == "ai"
    assert labeled.labels.industry_evidence


class TestNarrativeScope:
    """narrative_angle 只看标题：正文里的「实践/步骤/如何」不能触发 howto。"""

    def test_howto_not_triggered_by_body_only(self) -> None:
        labeled = label_text(
            "OpenAI 发布新模型",
            "该公司今日发布新模型。",
            "本文介绍具体实践步骤，以及如何上手、如何使用该模型的教程。",
            lexicon=ocean_lexicon(),
            config=ocean_config(),
        )
        assert "howto" not in labeled.labels.narrative_angle

    def test_howto_triggered_by_title(self) -> None:
        labeled = label_text(
            "如何用 OpenAI 提升效率：完整指南",
            "教程摘要。",
            "正文。",
            lexicon=ocean_lexicon(),
            config=ocean_config(),
        )
        assert "howto" in labeled.labels.narrative_angle


class TestTopicLexiconPrecision:
    """词表收紧的回归：泛词不能把「技术/行业/应用」类标签洒给所有新闻。"""

    def _label(self, title: str, summary: str = "") -> object:
        return label_text(
            title,
            summary,
            "",
            lexicon=ocean_lexicon(),
            config=ocean_config(),
        )

    def test_generic_words_do_not_trigger_technology(self) -> None:
        # 「模型」「架构」「推理」这类词在 AI 新闻里遍地都是，不应单独判定 technology
        labeled = self._label("某公司发布新模型", "采用新架构，推理速度提升。")
        assert "technology" not in labeled.labels.topics

    def test_bare_application_word_does_not_trigger(self) -> None:
        labeled = self._label("这款应用上线", "面向开发者开放。")
        assert "application" not in labeled.labels.topics

    def test_specific_industry_still_works(self) -> None:
        labeled = self._label("制造业供应链数字化", "车企与银行业客户增长。")
        assert "industry" in labeled.labels.topics

    def test_specific_tech_term_still_works(self) -> None:
        labeled = self._label("团队完成预训练与微调", "使用量化与蒸馏优化。")
        assert "technology" in labeled.labels.topics

    def test_term_name_is_not_a_bare_alias(self) -> None:
        """`_aliases()` 会自动把 name 加入别名，所以 name 不能是裸泛词。

        回归：technology/industry/application 的 name 曾分别是
        「技术」「产业」「应用」，导致这些泛词永远命中，收紧 aliases 无效。
        """
        lexicon = ocean_lexicon()
        for term_id, bare in (
            ("technology", "技术"),
            ("industry", "产业"),
            ("application", "应用"),
        ):
            term = next(t for t in lexicon.topics if t.id == term_id)
            assert term.name != bare, f"{term_id} 的 name 不能是裸词「{bare}」"


class TestPrimarySubject:
    """`primary`：主语是不是事件标题里的主体；正文提及不算。"""

    def test_title_subject_is_primary(self) -> None:
        merged = merge_labels(
            [_label("OpenAI 发布 GPT-5 模型")], evidence_tier="weak", config=ocean_config()
        )
        openai = next(s for s in merged.subjects if s["id"] == "openai")
        assert openai["primary"] is True

    def test_body_only_mention_is_not_primary(self) -> None:
        from ai_news_podcast.business.ocean.labels import _is_primary

        subject = {"name": "OpenAI", "aliases": ["OpenAI", "开放人工智能"]}
        assert _is_primary(subject, ["英伟达发布新一代加速卡"]) is False
        assert _is_primary(subject, ["OpenAI 发布 GPT-5"]) is True
        assert _is_primary(subject, []) is False

    def test_alias_in_title_counts(self) -> None:
        merged = merge_labels(
            [_label("谷歌发布新模型")], evidence_tier="weak", config=ocean_config()
        )
        google = next((s for s in merged.subjects if s["id"] == "google"), None)
        assert google is not None
        assert google["primary"] is True

    def test_union_keeps_primary_from_any_member(self) -> None:
        first = _label("OpenAI 发布新模型")
        second = _label("英伟达发布新卡", full_text="英伟达新卡。OpenAI 是客户。")
        merged = merge_labels([first, second], evidence_tier="weak", config=ocean_config())
        openai = next(s for s in merged.subjects if s["id"] == "openai")
        assert openai["primary"] is True
