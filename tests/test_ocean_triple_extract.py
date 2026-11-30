"""Stage 2 方案 B：三元组抽取（extract_item_triples / extract_triples）。

用**假解析器**跑，不依赖 spaCy 模型：本机与 CI 都未必装了 zh_core_web_sm，
而这层要测的是「谓词 → 三元组」的组装规则、主语兜底、宾语归一，不是依存树本身。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from ai_news_podcast.business.kg import triple_extract
from ai_news_podcast.business.kg.triple_cluster import OPEN_PREFIX
from ai_news_podcast.business.kg.types import (
    DepToken,
    FactsConfig,
    ParseResult,
    Predicate,
    SlotValue,
)

ROOT = Path(__file__).resolve().parents[1]
NLP_DIR = ROOT / "config" / "nlp"


def _token(text: str, idx: int, dep: str = "dobj", head: int = 0, pos: str = "NOUN") -> DepToken:
    return DepToken(i=idx, text=text, idx=idx, dep=dep, head=head, pos=pos)


class FakeParser:
    """返回预置 ParseResult 的假解析器：按子句文本查表。"""

    def __init__(self, table: dict[str, ParseResult]) -> None:
        self.table = table

    def analyze(self, text: str, lang: str = "zh", title: str = "") -> ParseResult:
        return self.table[text]


@pytest.fixture()
def lexicon():
    from ai_news_podcast.business.kg.lexicon import KGlexicon

    return KGlexicon.load(NLP_DIR)


def _run_extract(monkeypatch, *, parser, item, lexicon, sentences, clauses=None):
    """跑 extract_item_triples，把分句/选句打桩成可控输入。"""
    monkeypatch.setattr(
        triple_extract, "select_news_sentences", lambda text, cfg, title="": sentences
    )
    monkeypatch.setattr(
        triple_extract,
        "split_clauses",
        lambda sentence, max_chars=120: (clauses or {}).get(sentence, [sentence]),
    )
    monkeypatch.setattr(triple_extract, "extract_predicates", _fake_predicates)
    monkeypatch.setattr(triple_extract, "classify_relation", _fake_classify)
    monkeypatch.setattr(triple_extract, "build_candidates", _fake_candidates)
    monkeypatch.setattr(triple_extract, "resolve_mention", _fake_resolve)
    monkeypatch.setattr(
        triple_extract, "_title_subject", lambda title, lex: _TITLE_SUBJECT.get(title)
    )
    from ai_news_podcast.business.kg.schema import load_schemas

    return triple_extract.extract_item_triples(
        item,
        lexicon=lexicon,
        parser=parser,
        config=FactsConfig(),
        schemas=load_schemas(),
        reporting={"表示", "称"},
    )


# ---- 打桩用的简单规则表 ----
_TITLE_SUBJECT: dict[str, SlotValue] = {}
_PREDICATES: dict[str, list[Predicate]] = {}
_CLASSIFY: dict[str, tuple[str, str, str]] = {}
_CANDIDATES: dict[str, list[Any]] = {}
_MENTIONS: dict[int, SlotValue] = {}


def _fake_predicates(parse, reporting=None):
    return _PREDICATES.get(parse.text, [])


def _fake_classify(parse, pred, lexicon):
    return _CLASSIFY.get(pred.verb_text)


class _FakeCandidate:
    def __init__(self, object_slot: SlotValue) -> None:
        self.slots = {"object": object_slot}


def _fake_candidates(parse, pred, match, ctx):
    return _CANDIDATES.get(pred.verb_text, [])


def _fake_resolve(parse, index, **kwargs):
    return _MENTIONS.get(index)


def _reset() -> None:
    for table in (_TITLE_SUBJECT, _PREDICATES, _CLASSIFY, _CANDIDATES, _MENTIONS):
        table.clear()


def _parse(text: str, tokens: list[DepToken] | None = None) -> ParseResult:
    return ParseResult(text=text, tokens=tokens or [], root_index=0)


@pytest.fixture(autouse=True)
def _clean():
    _reset()
    yield
    _reset()


class TestExtractItemTriples:
    def test_basic_triple(self, monkeypatch, lexicon) -> None:
        _TITLE_SUBJECT["OpenAI 发布 GPT-5"] = SlotValue("s", "OpenAI", "openai", "company")
        _PREDICATES["OpenAI 发布 GPT-5"] = [
            Predicate(verb_index=1, verb_text="发布", subjects=(0,), objects=(2,))
        ]
        _CLASSIFY["发布"] = ("release", "release", "发布")
        _CANDIDATES["发布"] = [_FakeCandidate(SlotValue("o", "GPT-5", "gpt-5", "product"))]
        _MENTIONS[0] = SlotValue("s", "OpenAI", "openai", "company")
        item = {"item_id": "i1", "title": "OpenAI 发布 GPT-5", "full_text": "OpenAI 发布 GPT-5"}

        rows = _run_extract(
            monkeypatch,
            parser=FakeParser({"OpenAI 发布 GPT-5": _parse("OpenAI 发布 GPT-5")}),
            item=item,
            lexicon=lexicon,
            sentences=["OpenAI 发布 GPT-5"],
        )

        assert len(rows) == 1
        triple = rows[0]
        assert triple.subject_id == "openai"
        assert triple.predicate == "release"
        assert triple.object_id == "gpt-5"
        assert triple.item_id == "i1"

    def test_inherited_subject_is_dropped(self, monkeypatch, lexicon) -> None:
        """句内没主语 → **丢弃**这条三元组，不再兜底到标题主体。

        修订（2026-11-29 实测）：原先兜底让 63% 的三元组主语是「继承」来的，
        原文并没有说这句话的主语是谁，退回去填的多半不对。宁可少抽，不能瞎填。
        （覆盖率从 97% 降到 70%，这个代价是有意接受的。）
        """
        _TITLE_SUBJECT["OpenAI 发布 GPT-5"] = SlotValue("s", "OpenAI", "openai", "company")
        _PREDICATES["推出了新模型"] = [
            Predicate(verb_index=0, verb_text="推出", subjects=(), objects=(1,))
        ]
        _CLASSIFY["推出"] = ("release", "release", "推出")
        _CANDIDATES["推出"] = [_FakeCandidate(SlotValue("o", "新模型", "gpt-6", "product"))]
        item = {"item_id": "i1", "title": "OpenAI 发布 GPT-5", "full_text": "推出了新模型"}

        rows = _run_extract(
            monkeypatch,
            parser=FakeParser({"推出了新模型": _parse("推出了新模型")}),
            item=item,
            lexicon=lexicon,
            sentences=["推出了新模型"],
        )

        assert rows == []

    def test_no_subject_anywhere_skips(self, monkeypatch, lexicon) -> None:
        """主语既不在句中、也没有标题主体 → 跳过（不能瞎猜主语）。"""
        _PREDICATES["发布了新产品"] = [
            Predicate(verb_index=0, verb_text="发布", subjects=(), objects=(1,))
        ]
        _CLASSIFY["发布"] = ("release", "release", "发布")
        item = {"item_id": "i1", "title": "一条没有主体的标题", "full_text": "发布了新产品"}

        rows = _run_extract(
            monkeypatch,
            parser=FakeParser({"发布了新产品": _parse("发布了新产品")}),
            item=item,
            lexicon=lexicon,
            sentences=["发布了新产品"],
        )

        assert rows == []

    def test_open_entity_object_keeps_open_prefix(self, monkeypatch, lexicon) -> None:
        """词表外宾语保留原文并加 open: 前缀，仍可参与 L1 强合并。"""
        _TITLE_SUBJECT["某公司发布新工具"] = SlotValue("s", "某公司", "someco", "company")
        _PREDICATES["某公司发布新工具"] = [
            Predicate(verb_index=1, verb_text="发布", subjects=(0,), objects=(2,))
        ]
        _CLASSIFY["发布"] = ("release", "release", "发布")
        _CANDIDATES["发布"] = [_FakeCandidate(SlotValue("o", "某新工具", "", "other"))]
        _MENTIONS[0] = SlotValue("s", "某公司", "someco", "company")
        item = {"item_id": "i1", "title": "某公司发布新工具", "full_text": "某公司发布新工具"}

        rows = _run_extract(
            monkeypatch,
            parser=FakeParser({"某公司发布新工具": _parse("某公司发布新工具")}),
            item=item,
            lexicon=lexicon,
            sentences=["某公司发布新工具"],
        )

        assert rows[0].object_id == f"{OPEN_PREFIX}某新工具"

    def test_generic_object_is_dropped(self, monkeypatch, lexicon) -> None:
        """宾语是「模型/平台/产品」这类泛词 → 置空，避免 L1 把所有「发布模型」连成一坨。"""
        _TITLE_SUBJECT["OpenAI 发布了模型"] = SlotValue("s", "OpenAI", "openai", "company")
        _PREDICATES["OpenAI 发布了模型"] = [
            Predicate(verb_index=1, verb_text="发布", subjects=(0,), objects=(2,))
        ]
        _CLASSIFY["发布"] = ("release", "release", "发布")
        _CANDIDATES["发布"] = [_FakeCandidate(SlotValue("o", "模型", "", "other"))]
        _MENTIONS[0] = SlotValue("s", "OpenAI", "openai", "company")
        item = {"item_id": "i1", "title": "OpenAI 发布了模型", "full_text": "OpenAI 发布了模型"}

        rows = _run_extract(
            monkeypatch,
            parser=FakeParser({"OpenAI 发布了模型": _parse("OpenAI 发布了模型")}),
            item=item,
            lexicon=lexicon,
            sentences=["OpenAI 发布了模型"],
        )

        assert len(rows) == 1
        assert rows[0].object_id == ""

    def test_other_predicate_is_dropped(self, monkeypatch, lexicon) -> None:
        """谓词分类不出来（other）→ 丢弃。

        修订（2026-11-29 实测）：原先保留 other 当弱键，结果 77% 的三元组是
        「让/有/是/看/表示」这类功能动词，把聚类键彻底淹没。现在 other 一律不产出。
        """
        _TITLE_SUBJECT["OpenAI 有动作"] = SlotValue("s", "OpenAI", "openai", "company")
        _PREDICATES["OpenAI 有动作"] = [
            Predicate(verb_index=1, verb_text="有", subjects=(0,), objects=(2,))
        ]
        _MENTIONS[0] = SlotValue("s", "OpenAI", "openai", "company")
        item = {"item_id": "i1", "title": "OpenAI 有动作", "full_text": "OpenAI 有动作"}

        rows = _run_extract(
            monkeypatch,
            parser=FakeParser({"OpenAI 有动作": _parse("OpenAI 有动作")}),
            item=item,
            lexicon=lexicon,
            sentences=["OpenAI 有动作"],
        )

        assert rows == []

    def test_parse_failure_is_skipped(self, monkeypatch, lexicon) -> None:
        """单子句解析抛错 → 跳过该句，不拖垮整条条目。"""

        class ExplodingParser:
            def analyze(self, text, lang="zh", title=""):
                raise RuntimeError("boom")

        _TITLE_SUBJECT["标题"] = SlotValue("s", "OpenAI", "openai", "company")
        item = {"item_id": "i1", "title": "标题", "full_text": "内容"}

        rows = _run_extract(
            monkeypatch,
            parser=ExplodingParser(),
            item=item,
            lexicon=lexicon,
            sentences=["内容"],
        )

        assert rows == []


class TestExtractTriples:
    def test_missing_parser_returns_empty_with_reason(self, lexicon, monkeypatch) -> None:
        """拿不到依存模型时返回空结果，但把原因写进统计（不能静默返回空）。"""
        monkeypatch.setattr(
            triple_extract.DepParser, "load", classmethod(lambda cls, lex, **kw: None)
        )

        result = triple_extract.extract_triples(
            [{"item_id": "i1", "title": "OpenAI 发布 GPT-5", "full_text": "正文"}],
            lexicon=lexicon,
            parser=None,
            n_process=1,
        )

        assert result.triples == []
        assert result.stats.errors == ["spacy 模型不可用，无法抽取三元组"]
