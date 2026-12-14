"""公司间关系抽取（entity_relations）：边方向、多实体去噪、置信度分级。"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from ai_news_podcast.business.kg import entity_relations as rel_mod
from ai_news_podcast.business.kg.entity_relations import (
    DIRECTED,
    RELATION_WORDS,
    EntityRelation,
    extract_relations,
)
from ai_news_podcast.business.kg.lexicon import KGlexicon
from ai_news_podcast.business.kg.types import DepToken, ParseResult

ROOT = Path(__file__).resolve().parents[1]
NLP_DIR = ROOT / "config" / "nlp"


@pytest.fixture(scope="module")
def lexicon():
    return KGlexicon.load(NLP_DIR)


def _parse(clause: str, spans: list[tuple[int, int, str, str]]) -> ParseResult:
    """构造一个只带 spans 的 ParseResult（这层只关心句中有哪些实体）。"""
    from ai_news_podcast.business.kg.types import LexiconSpan

    return ParseResult(
        text=clause,
        tokens=[DepToken(i=0, text=clause, idx=0, dep="ROOT", head=0, pos="VERB")],
        spans=[
            LexiconSpan(start=s, end=e, name=name, entity_id=eid, kind="company", source="lex")
            for s, e, eid, name in spans
        ],
        root_index=0,
    )


class TestRelationsInClause:
    def test_directed_relation_head_to_tail(self, lexicon) -> None:
        """有方向的关系：第一个实体 → 第二个（Arm 起诉 Qualcomm）。"""
        clause = "Arm 曾在 2022 年起诉 Qualcomm"
        parse = _parse(clause, [(0, 3, "arm", "Arm"), (18, 26, "qualcomm", "Qualcomm")])

        rows = rel_mod.relations_in_clause(clause, parse, company={"arm", "qualcomm"}, item_id="i1")

        assert len(rows) == 1
        assert rows[0].head_id == "arm"
        assert rows[0].tail_id == "qualcomm"
        assert rows[0].relation == "legal"
        assert rows[0].confidence == "high"

    def test_partnership_is_bidirectional_not_directed(self, lexicon) -> None:
        """合作类不标方向，但仍是一条边；并且 partnership 在 DIRECTED 里是 False。"""
        assert DIRECTED["partnership"] is False
        clause = "知乎与 DeepSeek 达成内容合作"
        parse = _parse(clause, [(0, 2, "zhihu", "知乎"), (3, 11, "deepseek", "DeepSeek")])

        rows = rel_mod.relations_in_clause(
            clause, parse, company={"zhihu", "deepseek"}, item_id="i1"
        )

        assert len(rows) == 1
        assert rows[0].relation == "partnership"

    def test_multi_entity_does_not_connect_pairwise(self, lexicon) -> None:
        """三个以上实体：不两两连边，只连第一条 → 其余，最多 3 条。

        2026-12-01 实测的坑：「工业和信息化部联合国家网信办、国家发展改革委…」
        两两连边会一次产出 6 条「合作」边，全是「一起被提到」而非真合作。
        """
        # 用 6 个实体：两两连边会是 5 条（从 head 连到全部其余），
        # 收紧后是 3 条（unique[1:4]）。4 个实体的用例区分不出这两种实现
        # （4 个时两边都是 3 条），所以这里必须用 ≥5 个。
        names = ["工业和信息化部", "国家网信办", "国家发展改革委", "某某公司", "另一公司"]
        ids = ["miit", "cac", "ndrc", "co1", "co2"]
        clause = "工业和信息化部联合" + "、".join(names[1:]) + "发布方案"
        parse = _parse(
            clause,
            [
                (clause.index(name), clause.index(name) + len(name), eid, name)
                for eid, name in zip(ids, names, strict=True)
            ],
        )

        rows = rel_mod.relations_in_clause(clause, parse, company=set(ids), item_id="i1")

        # 5 个实体：收紧后是 3 条（unique[1:4]），不收紧会是 4 条
        assert len(rows) == 3, f"预期 3 条，实际 {len(rows)} 条 —— 多实体两两连边了"
        assert all(row.head_id == "miit" for row in rows)

    def test_single_entity_makes_no_edge(self, lexicon) -> None:
        clause = "知乎发布了新功能"
        parse = _parse(clause, [(0, 2, "zhihu", "知乎")])

        rows = rel_mod.relations_in_clause(clause, parse, company={"zhihu"}, item_id="i1")

        assert rows == []

    def test_no_relation_word_makes_no_edge(self, lexicon) -> None:
        """句中有两个公司但没有关系词 → 不连边（避免把「一起被提到」当关系）。"""
        clause = "阿里和腾讯都参加了这场会议"
        parse = _parse(clause, [(0, 2, "alibaba", "阿里"), (3, 5, "tencent", "腾讯")])

        rows = rel_mod.relations_in_clause(
            clause, parse, company={"alibaba", "tencent"}, item_id="i1"
        )

        assert rows == []

    def test_company_not_in_lexicon_is_ignored(self, lexicon) -> None:
        """不在词表里的实体不参与（词表外的同名不同司容易被误连）。"""
        clause = "某某初创与 OpenAI 达成合作"
        parse = _parse(clause, [(0, 4, "", "某某初创"), (5, 11, "openai", "OpenAI")])

        rows = rel_mod.relations_in_clause(clause, parse, company={"openai"}, item_id="i1")

        assert rows == []


class TestExtractRelations:
    def test_medium_confidence_edges_are_dropped(self, monkeypatch, lexicon) -> None:
        """medium 置信边一律丢弃（实测 medium 的 16 条里几乎全是假关系）。"""
        rows = [
            EntityRelation("a", "A", "partnership", "b", "B", confidence="high"),
            EntityRelation("a", "A", "partnership", "c", "C", confidence="medium"),
        ]
        monkeypatch.setattr(rel_mod, "relations_in_clause", lambda *a, **k: list(rows))
        monkeypatch.setattr(rel_mod, "_company_ids", lambda lex: {"a", "b", "c"})
        monkeypatch.setattr(rel_mod, "select_news_sentences", lambda text, cfg, title="": ["x"])
        monkeypatch.setattr(rel_mod, "split_clauses", lambda s, max_chars=120: [s])
        monkeypatch.setattr(
            rel_mod,
            "detect_language",
            lambda item: "zh",
        )
        monkeypatch.setattr(rel_mod, "item_text", lambda item: "正文")

        class _P:
            def analyze(self, clause: str, lang: str, title: str = "") -> Any:
                return _parse(clause, [])

        result = extract_relations(
            [{"item_id": "i1", "title": "某个标题足够长", "full_text": "正文"}],
            lexicon=lexicon,
            parser=_P(),
        )

        assert len(result.relations) == 1
        assert result.relations[0].confidence == "high"
        assert result.stats["dropped_medium"] == 1


class TestRelationWords:
    def test_longest_word_wins(self) -> None:
        """「战略合作」不能被「合作」压过。"""
        assert rel_mod.match_relation("双方达成战略合作") == "partnership"

    def test_specific_relations_map_correctly(self) -> None:
        assert rel_mod.match_relation("Arm 起诉 Qualcomm") == "legal"
        assert rel_mod.match_relation("微软收购 OpenAI") == "acquisition"
        assert rel_mod.match_relation("英伟达向台积电下单") == "supply"

    def test_unrelated_sentence_returns_none(self) -> None:
        assert rel_mod.match_relation("今天天气不错") is None

    def test_all_relation_words_have_direction_defined(self) -> None:
        """每个关系词映射出的规范关系，都要在 DIRECTED 里定义方向。"""
        missing = {rel for rel in RELATION_WORDS.values() if rel not in DIRECTED}
        assert not missing, f"未定义方向的关系：{missing}"


class TestRelationDistance:
    """关系词离实体太远时不算边——「同一句里各说各的」是主要噪声源。"""

    def test_far_apart_entities_make_no_edge(self, lexicon) -> None:
        filler = "，" + "无关内容" * 8
        clause = "甲公司宣布合作" + filler + "乙公司"
        spans = [
            (clause.index("甲公司"), clause.index("甲公司") + 3, "co1", "甲公司"),
            (clause.index("乙公司"), clause.index("乙公司") + 3, "co2", "乙公司"),
        ]
        parse = _parse(clause, spans)

        rows = rel_mod.relations_in_clause(clause, parse, company={"co1", "co2"}, item_id="i1")

        assert rows == []

    def test_close_entities_still_make_edge(self, lexicon) -> None:
        clause = "甲公司与乙公司达成合作"
        spans = [
            (clause.index("甲公司"), clause.index("甲公司") + 3, "co1", "甲公司"),
            (clause.index("乙公司"), clause.index("乙公司") + 3, "co2", "乙公司"),
        ]
        parse = _parse(clause, spans)

        rows = rel_mod.relations_in_clause(clause, parse, company={"co1", "co2"}, item_id="i1")

        assert len(rows) == 1
        assert rows[0].head_id == "co1"
        assert rows[0].tail_id == "co2"


class TestBareList:
    """并列列举不连有向边：「腾讯、红杉…等投资方参与」不等于「腾讯投资红杉」。"""

    def test_coordinated_list_makes_no_directed_edge(self, lexicon) -> None:
        clause = "腾讯、红杉中国和蓝驰创投等现有投资方也参与了这一轮"
        spans = [
            (clause.index("腾讯"), clause.index("腾讯") + 2, "tencent", "腾讯"),
            (clause.index("红杉中国"), clause.index("红杉中国") + 4, "sequoia", "红杉中国"),
        ]
        parse = _parse(clause, spans)

        rows = rel_mod.relations_in_clause(
            clause, parse, company={"tencent", "sequoia"}, item_id="i1"
        )

        assert rows == []

    def test_verb_between_entities_still_makes_edge(self, lexicon) -> None:
        clause = "腾讯投资了红杉中国"
        spans = [
            (clause.index("腾讯"), clause.index("腾讯") + 2, "tencent", "腾讯"),
            (clause.index("红杉中国"), clause.index("红杉中国") + 4, "sequoia", "红杉中国"),
        ]
        parse = _parse(clause, spans)

        rows = rel_mod.relations_in_clause(
            clause, parse, company={"tencent", "sequoia"}, item_id="i1"
        )

        assert len(rows) == 1
        assert rows[0].tail_id == "sequoia"


class TestPartialNameList:
    """别名只匹配到名称前缀时（「红杉」⊂「红杉中国」），并列列举仍要拦住。"""

    def test_partial_alias_still_detected_as_list(self, lexicon) -> None:
        clause = "该公司首轮融资的投资方包括高榕创投、红杉中国、腾讯以及上海未来产业基金。"
        spans = [
            (clause.index("红杉"), clause.index("红杉") + 2, "sequoia", "红杉"),
            (clause.index("腾讯"), clause.index("腾讯") + 2, "tencent", "腾讯"),
        ]
        parse = _parse(clause, spans)

        rows = rel_mod.relations_in_clause(
            clause,
            parse,
            company={"sequoia", "tencent"},
            item_id="i1",
            names={"sequoia": "红杉中国", "tencent": "腾讯"},
        )

        assert rows == []
