"""依存解析：模型加载、词表 span 合并、谓词抽取（事实层 S3）。"""

from __future__ import annotations

import logging
import re
from typing import Any

from ai_news_podcast.business.kg.entities import detect_open_entities
from ai_news_podcast.business.kg.lexicon import KGlexicon
from ai_news_podcast.business.kg.skeleton import (
    is_adverbial,
    load_metrics,
    merge_compound_subject,
    merge_numeric_tokens,
    metric_vocab,
)
from ai_news_podcast.business.kg.types import DepToken, LexiconSpan, ParseResult, Predicate

logger = logging.getLogger(__name__)

_KEEP_PIPES = ("tok2vec", "tagger", "attribute_ruler", "parser", "ner")
_SUBJECT_DEPS = ("nsubj", "nsubjpass", "nsubj:xsubj")
# nmod:range：带版本号的产品名常被 spaCy 标成范围修饰（如 "Seedance 2.5 flash"）。
# dep：spaCy 对「增长 12%」「提升了 30%」这类数值宾语常标成 dep/punct，
# 不收的话「腾讯云收入增长」就丢了 12%（2026-11-30 实测）。
_OBJECT_DEPS = ("dobj", "obj", "attr", "nmod:range")
_PREP_DEPS = ("nmod:prep", "nmod", "obl", "prep")
_COORD_DEPS = ("conj",)
_DESCEND_DEPS = ("ccomp", "xcomp", "parataxis")
_SIDE_VERB_DEPS = ("acl", "advcl", "relcl", "conj", "dep", "amod", "nmod")
_VERB_POS = ("VERB", "VA", "VC", "VE", "AUX")
_VERSION_RE = re.compile(r"v?\d+(?:\.\d+)+", re.IGNORECASE)


_DEFAULT_MODELS = {"zh": "zh_core_web_md", "en": "en_core_web_md"}
_FALLBACK_MODELS = {"zh": "zh_core_web_sm", "en": "en_core_web_sm"}


def best_models() -> dict[str, str]:
    """方案 B 用的解析模型：md 优先，没装就退回 sm。

    2026-11-30 实测对比：同一批句子里 md 把「英伟达第三季度营收达到 570 亿美元」
    的主语认对、把「同比增长 94%」的宾语认对；真实 120 条数据上 md 出 98 条三元组
    vs sm 82 条。但 md 也有变差的情况（「DeepSeek 并没有提供语音接口」），
    所以只在新链路里用，不改事实层的默认值。
    """
    try:
        import spacy

        return {
            lang: (md_name if spacy.util.is_package(md_name) else _FALLBACK_MODELS[lang])
            for lang, md_name in _DEFAULT_MODELS.items()
        }
    except Exception:  # pragma: no cover - spaCy 不可用时上层已有处理
        return dict(_FALLBACK_MODELS)


_NUMERIC_SURFACE_RE = re.compile(
    r"^\d+(?:\.\d+)?(?:万亿|亿|万|千|百)?(?:美元|人民币|元|港元|欧元|日元|%|％|个百分点|倍|台|张|辆|人|名|卡|次|折)?$"
)


def _is_numeric_surface(text: str) -> bool:
    """数字（可带量级和单位），用于数值宾语兜底。"""
    return bool(_NUMERIC_SURFACE_RE.match(str(text or "").strip()))


def detect_spans(
    lexicon: KGlexicon, text: str, lang: str = "zh", title: str = ""
) -> list[LexiconSpan]:
    """词典实体 + 未登录实体，按“起点升序、长词优先”去重叠。"""
    spans: list[LexiconSpan] = lexicon.find_spans(text)
    if lang == "zh" and text:
        try:
            opened = detect_open_entities(text, title)
        except Exception:
            opened = []
        for item in opened:
            if any(item.start < span.end and span.start < item.end for span in spans):
                continue
            spans.append(LexiconSpan(item.start, item.end, item.text, "", item.kind, "open"))
    spans.sort(key=lambda row: (row.start, -(row.end - row.start)))
    deduped: list[LexiconSpan] = []
    last_end = -1
    for span in spans:
        if span.start < last_end:
            continue
        deduped.append(span)
        last_end = span.end
    return deduped


def _entity_vocab(lexicon: KGlexicon) -> set[str]:
    """把词典里的实体/对象名称和别名收集成分词词表（只收 ≥2 字）。"""
    words: set[str] = set()
    for row in lexicon.lexicon.entities:
        for name in (row.name, *row.aliases):
            text = str(name or "").strip()
            if len(text) >= 2:
                words.add(text)
    for row in lexicon.lexicon.objects:
        for name in (row.name, *row.aliases):
            text = str(name or "").strip()
            if len(text) >= 2:
                words.add(text)
    return words


class _EntityMergeTokenizer:
    """默认分词器外面包一层：把“相邻且合起来是词表词/版本号”的 token 合并。

    只合并不拆分，尽量不破坏原模型（pkuseg）的分词分布。

    **默认关闭**（2026-12-01）：它重建 Doc 时丢掉了空格信息，实测把
    「Gemini 推出」拼成「Gemini推出」，动词被吞、整句主谓宾全错
    （tests/test_kg_fill.py::test_memory_summary_object_is_not_person 就是这条）。
    真要开，只在确认没有副作用的数据集上用。
    """

    def __init__(self, base: Any, vocab: set[str], metric_words: set[str] | None = None) -> None:
        self.base = base
        self.vocab = vocab
        self.metric_words = metric_words or set()

    def __call__(self, text: str) -> Any:
        from spacy.tokens import Doc

        doc = self.base(text)
        toks = list(doc)
        words: list[str] = []
        spaces: list[bool] = []
        i = 0
        while i < len(toks):
            best = i
            acc = toks[i].text
            for j in range(i + 1, min(i + 6, len(toks))):
                if toks[j].idx != toks[j - 1].idx + len(toks[j - 1].text):
                    break
                # 不跨词性合并：合并只能发生在「实体全名」或「版本号」上。
                # 2026-12-01 踩过：Gemini + 推出 被拼成「Gemini推出」，
                # 结果动词被吞掉、整句主谓宾全错。
                if toks[j].pos in _VERB_POS or toks[j - 1].pos in _VERB_POS:
                    break
                acc += toks[j].text
                if acc in self.vocab or _VERSION_RE.fullmatch(acc):
                    best = j
            words.append("".join(t.text for t in toks[i : best + 1]))
            end = toks[best].idx + len(toks[best].text)
            spaces.append(end < len(text) and text[end].isspace())
            i = best + 1
        # 数值合并（570/亿/美元 → 570亿美元）与复合名词合并（腾讯云/收入 → 腾讯云收入）。
        # 必须在词表实体合并**之后**做，否则「英伟达营收」会被拆成两半再各自合并。
        words = merge_numeric_tokens(words)
        words = merge_compound_subject(words, self.metric_words)
        return Doc(doc.vocab, words=words, spaces=[False] * len(words))


class DepParser:
    """中英双模型解析器；模型缺失时对应语言不可用。"""

    def __init__(
        self, nlps: dict[str, Any], lexicon: KGlexicon, *, custom_tokenizer: bool = False
    ) -> None:
        self.nlps = nlps
        self.lexicon = lexicon
        self.custom_tokenizer = custom_tokenizer
        if custom_tokenizer:
            vocab = _entity_vocab(lexicon)
            metrics = metric_vocab(load_metrics())
            for lang, nlp in nlps.items():
                if lang == "zh":
                    nlp.tokenizer = _EntityMergeTokenizer(
                        nlp.tokenizer, vocab, metric_words=metrics
                    )

    @classmethod
    def load(
        cls,
        lexicon: KGlexicon,
        *,
        models: dict[str, str] | None = None,
        custom_tokenizer: bool = False,
    ) -> DepParser | None:
        import spacy

        # 默认仍是 sm：事实层（build_facts）一直用它，换模型会改变既有测试与
        # 历史产物的口径。方案 B 的三元组抽取需要更准的句法，由 triple_extract
        # 显式传 ``BEST_MODELS``（md 优先、缺了退回 sm）。
        model_names = models or _FALLBACK_MODELS
        nlps: dict[str, Any] = {}
        for lang, name in model_names.items():
            try:
                nlp = spacy.load(name)
                nlp.select_pipes(enable=list(_KEEP_PIPES))
                nlps[lang] = nlp
            except Exception:
                logger.warning("spaCy 模型加载失败：%s（%s）", name, lang, exc_info=True)
        if not nlps:
            return None
        return cls(nlps, lexicon, custom_tokenizer=custom_tokenizer)

    @property
    def languages(self) -> tuple[str, ...]:
        return tuple(self.nlps)

    def analyze(self, text: str, lang: str = "zh", title: str = "") -> ParseResult:
        """解析一个子句：先合并词表实体/未登录实体，再跑依存。

        目标语言模型缺失时**不跨语言降级**：用 zh 模型解析英文（或反之）产出的
        依存树看着正常、实际是错的，会被当成有效结果写进 ``data/facts/``。
        这里直接抛错，由 ``analyze_many`` 记为失败，上层照常跳过该条。
        """
        nlp = self.nlps.get(lang)
        if nlp is None:
            raise LookupError(f"缺少 {lang} 语言的依存模型（已加载：{sorted(self.nlps)}）")
        spans = detect_spans(self.lexicon, text, lang, title)
        doc = nlp.tokenizer(text)
        self._merge_spans(doc, spans)
        for _, proc in nlp.pipeline:
            doc = proc(doc)
        tokens = [
            DepToken(
                i=token.i,
                text=token.text,
                idx=token.idx,
                dep=token.dep_,
                head=token.head.i,
                pos=token.pos_,
                ent_type=getattr(token, "ent_type_", "") or "",
            )
            for token in doc
        ]
        root_index = next((t.i for t in tokens if t.dep == "ROOT"), -1)
        ents = [
            (ent.text, int(ent.start_char), int(ent.end_char), str(ent.label_))
            for ent in getattr(doc, "ents", [])
        ]
        return ParseResult(text=text, tokens=tokens, spans=spans, root_index=root_index, ents=ents)

    def analyze_many(self, items: list[tuple[str, str]]) -> list[ParseResult | None]:
        """批量解析 [(text, lang)]；单条失败返回 None。"""
        results: list[ParseResult | None] = []
        for text, lang in items:
            try:
                results.append(self.analyze(text, lang))
            except LookupError:
                # 模型缺失是配置问题，不是单条坏数据：warning 级别，别只在 debug 里躺着。
                logger.warning("缺少 %s 依存模型，该条子句跳过解析：%s", lang, text[:50])
                results.append(None)
            except Exception:
                logger.debug("子句解析失败：%s", text[:50], exc_info=True)
                results.append(None)
        return results

    @staticmethod
    def _merge_spans(doc: Any, spans: list[LexiconSpan]) -> None:
        merges: list[tuple[int, int]] = []
        for span in spans:
            covered = [t for t in doc if t.idx < span.end and t.idx + len(t.text) > span.start]
            if len(covered) > 1:
                merges.append((covered[0].i, covered[-1].i + 1))
        if not merges:
            return
        merges.sort()
        with doc.retokenize() as retokenizer:
            used: list[tuple[int, int]] = []
            for start, end in merges:
                if any(not (end <= a or start >= b) for a, b in used):
                    continue
                used.append((start, end))
                retokenizer.merge(doc[start:end])


def _children(tokens: list[DepToken], index: int, deps: tuple[str, ...]) -> list[DepToken]:
    return [token for token in tokens if token.head == index and token.dep in deps]


def _recover_subject_left_of(tokens: list[DepToken], verb_index: int) -> list[DepToken]:
    """动词左边最近的、非状语的 NOUN/PROPN 当作主语候选。

    只用于「原本有主语但被状语过滤掉」的情况，避免把无关名词捡成主语。
    """
    for offset in range(1, min(6, verb_index + 1)):
        candidate = tokens[verb_index - offset]
        if candidate.dep in ("punct", "cc", "conj"):
            return []
        if candidate.pos not in ("NOUN", "PROPN", "NUM"):
            continue
        if is_adverbial(candidate.text):
            continue
        return [candidate]
    return []


def extract_predicates(
    parse: ParseResult,
    reporting: set[str] | None = None,
) -> list[Predicate]:
    """从解析结果抽谓词：root 动词 + 引述从句动词。"""
    if parse.root_index < 0:
        return []
    tokens = parse.tokens
    root = tokens[parse.root_index]
    predicate_indices: list[int] = []
    if root.pos in _VERB_POS:
        predicate_indices.append(root.i)
    predicate_indices.extend(
        child.i for child in _children(tokens, root.i, _DESCEND_DEPS) if child.pos in _VERB_POS
    )
    if root.pos not in _VERB_POS:
        # root 是名词/形容词时（"创维推出…"根是显示器、"台积电并购后…"根是改造），
        # 从定语从句/状语从句/并列结构里补动词
        predicate_indices.extend(
            token.i for token in tokens if token.pos in _VERB_POS and token.dep in _SIDE_VERB_DEPS
        )
    else:
        predicate_indices.extend(
            token.i
            for token in tokens
            if token.pos in _VERB_POS and token.dep in ("acl", "advcl", "relcl")
        )
    predicate_indices = sorted(set(predicate_indices))
    rows: list[Predicate] = []
    for index in predicate_indices:
        verb = tokens[index]
        subjects = _children(tokens, index, _SUBJECT_DEPS)
        subjects.extend(
            [
                child
                for subject in list(subjects)
                for child in _children(tokens, subject.i, _COORD_DEPS)
            ]
        )
        # 状语不能当主语：「腾讯云收入同比增长 12%」里 spaCy 把「同比」标成 nsubj，
        # 不收掉的话主语就丢了（2026-11-30 实测）。去掉后该谓词要么没主语、要么由
        # 上层用标题主体兜底。
        had_subject = bool(subjects)
        subjects = [subject for subject in subjects if not is_adverbial(subject.text)]
        # 状语被去掉后主语空了：回到动词左边找最近的「名词性主语候选」。
        # 「腾讯云收入同比增长 12%」里，sunny 把「同比」当 nsubj、「腾讯云收入」标成
        # nmod:assmod；去掉状语后，正确的主语就是左边这个名词短语。
        if had_subject and not subjects:
            subjects = _recover_subject_left_of(tokens, index)
        objects = [
            child for child in _children(tokens, index, _OBJECT_DEPS) if child.pos != "PUNCT"
        ]
        # 没有标准宾语时，补一个「dep 标注的数值 token」。
        # spaCy 会把「增长 12%」「提升了 30%」的数值标成 dep/punct，但它同时也会把
        # 其他杂项标成 dep——直接并进 _OBJECT_DEPS 会让 build_candidates 走错分支
        # （2026-12-01：比亚迪推出刀片电池 从 1 张卡变 0 张）。
        # 所以只在不冲突时补**数值**，且限定在原本没有宾语的情况下。
        if not objects:
            objects = [
                child
                for child in _children(tokens, index, ("dep",))
                if child.pos == "NUM" and _is_numeric_surface(child.text)
            ]
        objects.extend(
            [
                child
                for child in _children(tokens, index, _COORD_DEPS)
                if child.pos in ("NOUN", "PROPN", "NUM", "X")
            ]
        )
        attrs = _children(tokens, index, ("attr",))
        preps: list[tuple[str, int]] = []
        for child in _children(tokens, index, _PREP_DEPS):
            prep_name = ""
            for grand in _children(tokens, child.i, ("case",)):
                prep_name = grand.text
                break
            if not prep_name and child.dep == "prep":
                prep_name = child.text
            if not prep_name:
                continue
            preps.append((prep_name.lower(), child.i))
            for grand in _children(tokens, child.i, ("pobj",)):
                preps.append((prep_name.lower(), grand.i))  # noqa: PERF401
        rows.append(
            Predicate(
                verb_index=index,
                verb_text=verb.text,
                subjects=tuple(sorted({subject.i for subject in subjects})),
                objects=tuple(sorted({obj.i for obj in objects})),
                attrs=tuple(sorted({attr.i for attr in attrs})),
                preps=tuple(sorted(set(preps))),
                reported=index != parse.root_index and verb.dep in _DESCEND_DEPS,
            )
        )
    return rows


__all__ = ["DepParser", "extract_predicates"]
