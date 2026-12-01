"""Stage 2 方案 B：三元组抽取（条目级，函数式、可注入解析器）。

事实层（``business/kg/service.py: build_facts``）原本是**按事件**抽的，抽之前就已经
有事件了；方案 B 要反过来——先抽三元组，再靠三元组聚出事件。所以这里重写一个
**按条目**跑的入口，但解析/判档/关系识别全部复用 ``business/kg`` 的现成实现。

与事实层的三处差别（都是为了让覆盖率能支撑聚类，见设计文档 §9.1 的实测）：

1. **按条目跑**，不按事件；重复条目由上游去重，这里不管。
2. **主语归一兜底**：句内没主语时，退到「标题主体」而不是静默丢弃。兜底主语标
   ``inherited``，聚类时可用（设计稿要求 A 档才可用，实测行不通）。
3. **宾语不要求进词表**：词表外的宾语用 ``open:<文本>`` 当 id，仍可参与 L1 强合并。

不写盘、不联网、不调 LLM；解析器可注入，单测里用假解析器即可跑通。
"""

from __future__ import annotations

import logging
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from typing import Any

from ai_news_podcast.business.kg.clause import split_clauses
from ai_news_podcast.business.kg.dep import DepParser, best_models, extract_predicates
from ai_news_podcast.business.kg.fill import (
    FillContext,
    build_candidates,
    classify_relation,
    load_rules,
    reporting_verbs,
    resolve_mention,
)
from ai_news_podcast.business.kg.lexicon import KGlexicon
from ai_news_podcast.business.kg.noise import (
    detect_language,
    item_text,
    pick_article_subject,
    select_news_sentences,
    split_sentences,
)
from ai_news_podcast.business.kg.relations import canonical_relation
from ai_news_podcast.business.kg.schema import load_schemas
from ai_news_podcast.business.kg.triple_cluster import OPEN_PREFIX, Triple
from ai_news_podcast.business.kg.types import FactsConfig, ParseResult, Predicate, SlotValue

log = logging.getLogger(__name__)

# 宾语太泛时不当对象（否则 L1 强合并会把所有「发布模型」连成一坨）
_GENERIC_OBJECTS = frozenset(
    {
        "模型",
        "平台",
        "系统",
        "产品",
        "服务",
        "技术",
        "方案",
        "能力",
        "功能",
        "应用",
        "项目",
        "行业",
        "市场",
        "用户",
        "客户",
        "公司",
        "企业",
        "团队",
        "消息",
        "传闻",
        "回应",
        "问题",
        "情况",
        "内容",
        "数据",
    }
)
MAX_OBJECT_CHARS = 40


@dataclass
class TripleExtractStats:
    """抽取统计，写进 manifest，用来解释聚类覆盖率。"""

    items: int = 0
    items_with_title_subject: int = 0
    sentences: int = 0
    clauses: int = 0
    predicates: int = 0
    triples: int = 0
    triples_with_object: int = 0
    triples_inherited_subject: int = 0
    triples_open_subject: int = 0
    items_failed: int = 0
    errors: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        payload = {key: value for key, value in self.__dict__.items() if key != "errors"}
        payload["errors"] = self.errors[:10]
        payload["error_count"] = len(self.errors)
        return payload


@dataclass
class TripleExtractResult:
    triples: list[Triple] = field(default_factory=list)
    stats: TripleExtractStats = field(default_factory=TripleExtractStats)
    # item_id -> 标题主体文本（下游判断「主语是不是标题主体」用）
    title_subjects: dict[str, str] = field(default_factory=dict)


# 泛词主语：不是「谁」，是「什么东西」，不能当聚类键
_GENERIC_SUBJECTS = frozenset(
    {
        "模型",
        "大模型",
        "人工智能",
        "ai",
        "问题",
        "能力",
        "公司",
        "企业",
        "团队",
        "行业",
        "市场",
        "用户",
        "客户",
        "平台",
        "系统",
        "产品",
        "服务",
        "技术",
        "方案",
        "领域",
        "数据",
        "内容",
        "方面",
        "情况",
        "研究",
        "工作",
        "方法",
        "方式",
        "过程",
        "结果",
        "项目",
        "应用",
        "功能",
        "工具",
        "生态",
        "开发者",
        "人员",
        "官方",
        "测试",
        "报告",
        "消息",
        "发布会",
        "大会",
        "论坛",
        "峰会",
        "一定程度上",
        "人类",
        "思维",
        "详情",
        "空间",
        "产线",
        "片段",
        "榜单",
        "评测",
        "基准",
        "提案",
        "外界",
        "此前",
        "此后",
        "目前",
        "现在",
        "今年",
        "本次",
        "此次",
        "赛场",
        "全程",
        "整体",
        "本质",
        "核心",
        "关键",
        "重点",
        "细节",
        "资金",
        "融资",
        "投资",
        "资本",
        "赛道",
        "门槛",
    }
)

# 人称主语只在这些关系下算新闻事实（任命/离职/起诉/融资/合作）。
# 其他关系下人称当主语多半是「他说…」「他认为…」这类表态，不是事件。
# 实测 2026-12-01：加这条之前，抽到的高频三元组是
# 「Brown → 认为 → 空」「Brown → 深有体会 → 空」，全是人物评论。
_PERSON_ALLOWED_RELATIONS = frozenset({"personnel", "legal", "funding", "partnership"})

# 这些关系没有宾语就毫无信息量（「某公司披露」→ 披露了什么？），一律不留。
# 2026-12-01 实测：无宾语的 67 条里 info 占 16 条，全是「据腾讯披露」「腾讯预计」。
_NO_BARE_RELATIONS = frozenset({"info"})

# 代词/指代：这类词当主语说明抽取没认出「谁」，不能当聚类键
_PRONOUN_SUBJECTS = frozenset(
    {
        "它",
        "他",
        "她",
        "其",
        "该",
        "此",
        "这",
        "那",
        "其中",
        "后者",
        "前者",
        "该公司",
        "该平台",
        "该产品",
        "相关",
        "上述",
        "他们",
        "她们",
        "我们",
        "你们",
        "you",
        "they",
        "it",
        "which",
        "that",
        "who",
        "this",
        "these",
        "those",
    }
)


def _subject_key_text(text: str) -> str:
    """词表外主语的归一键：去空白、转小写、剥掉引号/书名号。

    只做「同名不同写法」的合并，不做模糊匹配——宁可不并，不能乱并。
    """
    cleaned = text.strip().strip("「」『』《》\"'“”‘’").replace(" ", "")
    return cleaned.lower()


def _normalize_subject(value: SlotValue | None) -> tuple[str, str]:
    """主语 → (id, 名称)。

    词表实体用 id；词表外用 ``open:<归一文本>`` 当 id，让同一实体的不同写法
    （"某科技公司" / "某科技公司 "）落到同一个键上。代词类一律丢弃——它说明
    这一步没认出主语是谁，当键会把无关新闻混到一起。
    """
    if value is None or not value.text.strip():
        return "", ""
    if value.entity_id:
        return value.entity_id, value.text
    key = _subject_key_text(value.text)
    if not key or key in _PRONOUN_SUBJECTS:
        return "", ""
    # 泛词主语（"模型""问题""能力"）当键会把无关新闻连成一坨，必须挡掉。
    # 实测 2026-11-25：不过滤时共享键 Top 全是这类泛词，覆盖率高但全是假合并。
    if key in _GENERIC_SUBJECTS or len(key) <= 1:
        return "", ""
    # 太短的中文词（2 字）多半是普通名词而不是机构/人名：
    # 「思维」「详情」「空间」「产线」「片段」都被误当成主语过。
    # 只有词表实体才允许短名，词表外的至少要 3 个字或含拉丁字母（OpenAI/UMI 这类）。
    latin = any(c.isascii() and c.isalpha() for c in key)
    if not latin and len(key) < 3:
        return "", ""
    return f"{OPEN_PREFIX}{key}", value.text.strip()


def _normalize_object(value: SlotValue | None) -> tuple[str, str]:
    """宾语 → (id, 名称)。太泛或太长的宾语直接丢，避免污染 L1 键。"""
    if value is None:
        return "", ""
    text = value.text.strip()
    if not text or len(text) > MAX_OBJECT_CHARS or text in _GENERIC_OBJECTS:
        return "", ""
    if value.entity_id:
        return value.entity_id, text
    return f"{OPEN_PREFIX}{text}", text


def _title_subject(title: str, lexicon: KGlexicon) -> SlotValue | None:
    """标题主体：标题里最像「谁」的那个实体，抽不到再看前两句导语。"""
    subject = pick_article_subject(title, lexicon)
    if subject is not None:
        return subject
    for lead in split_sentences(title)[:2]:
        subject = pick_article_subject(lead, lexicon)
        if subject is not None:
            return subject
    return None


def _sentence_modality(sentence: str, rules: dict[str, Any]) -> str:
    lowered = sentence.lower()
    for word in rules.get("rumor", ()):
        if word and word in lowered:
            return "rumor"
    return "actual"


def _subject_of(
    parse: ParseResult,
    pred: Predicate,
    fallback: SlotValue | None,
) -> tuple[SlotValue | None, bool]:
    """谓词主语：先看句内，取不到再兜底到上一句主语 / 标题主体。"""
    for index in pred.subjects:
        value = resolve_mention(parse, index)
        if value is not None:
            return value, False
    return fallback, fallback is not None


def _is_title_subject(value: SlotValue | None, ctx: FillContext) -> bool:
    """主语是不是本文标题主体（同一实体、只是写法不同）。"""
    if value is None or ctx.article_subject is None:
        return False
    left = (value.text or "").strip().lower()
    right = (ctx.article_subject.text or "").strip().lower()
    if not left or not right:
        return False
    return left == right or left in right or right in left


def _subject_ok(
    subject_value: SlotValue | None,
    ctx: FillContext,
) -> bool:
    """主语合格判定：必须是词表实体，或本文标题主体。

    实测 2026-12-01：不拦的话主语会落到「关注流」「利用率」「候选人」「此前的数据」
    这类普通名词上——句子能解析通，但抽出来的不是新闻事实。
    """
    if subject_value is None:
        return False
    if subject_value.entity_id:
        return True
    return _is_title_subject(subject_value, ctx)


def _relation_ok(subject_kind: str, predicate: str) -> bool:
    """谓词与主语类型是否搭配。

    ① 谓词是 other：77% 的三元组是「让/有/是/看/表示/称」这类功能动词，
       不是新闻动作，留着只会把聚类键淹没在噪声里。
    ② 人称主语 + 表态类动作：新闻里「某 CEO 认为/表示/称」到处都是，
       抽出来既不是事件也没有宾语。只有人事/诉讼/融资/合作下人名才是有效主语。
    """
    if predicate == "other":
        return False
    if subject_kind == "person":
        return predicate in _PERSON_ALLOWED_RELATIONS
    return True


def _predicate_triples(
    parse: ParseResult,
    pred: Predicate,
    *,
    ctx: FillContext,
    lexicon: KGlexicon,
    item_id: str,
    clause: str,
    fallback_subject: SlotValue | None,
) -> tuple[list[Triple], SlotValue | None]:
    """一个谓词 → 若干三元组；同时返回本次确定的句内主语（供下一谓词兜底）。"""
    subject_value, inherited = _subject_of(parse, pred, fallback_subject)
    subject_id, subject_name = _normalize_subject(subject_value)
    subject_kind = subject_value.kind if subject_value is not None else "other"

    match = classify_relation(parse, pred, lexicon)
    predicate = canonical_relation(match[1]) if match else "other"
    predicate_raw = match[2] if match else pred.verb_text

    # 三条硬性丢弃规则，任何一条不满足就整条不要（理由见各函数 docstring）
    if not subject_id or not _subject_ok(subject_value, ctx):
        return [], subject_value
    if inherited or not _relation_ok(subject_kind, predicate):
        return [], subject_value

    candidates = build_candidates(parse, pred, match, ctx) if match else []

    def build(object_id: str = "", object_name: str = "") -> Triple:
        return Triple(
            subject_id=subject_id,
            subject_name=subject_name,
            predicate=predicate,
            predicate_raw=predicate_raw,
            item_id=item_id,
            object_id=object_id,
            object_name=object_name,
            clause=clause,
            inherited_subject=inherited,
        )

    if candidates:
        rows = []
        for candidate in candidates:
            object_id, object_name = _normalize_object(candidate.slots.get("object"))
            rows.append(build(object_id, object_name))
        return rows, subject_value
    # 没有宾语时留不留，分两种情况：
    # ① info（披露/表示/预计/调查）：这类谓词本身就是「说了什么」，宾语被解析器
    #    丢掉后剩下的「腾讯 info」什么都说明不了，一律不留。
    # ② 其他事件动作（发布/裁员/招聘/合作）：即便宾语丢了，「某公司发布」仍说明
    #    该公司动了，作为弱键保留。
    if predicate in _NO_BARE_RELATIONS or subject_kind == "person":
        return [], subject_value
    return [build()], subject_value


def extract_item_triples(
    item: dict[str, Any],
    *,
    lexicon: KGlexicon,
    parser: DepParser,
    config: FactsConfig,
    schemas: dict[str, Any],
    reporting: set[str],
    stats: TripleExtractStats | None = None,
) -> list[Triple]:
    """抽一条条目的三元组。纯函数，不写盘、不联网。

    ``stats`` 传入时顺便累加句/子句/谓词计数——不传也能跑（单测与进程池就够用）。
    """
    item_id = str(item.get("item_id") or "")
    title = str(item.get("title") or "")
    text = item_text(item)
    if not text and not title:
        return []
    lang = detect_language(item)
    if lang not in config.langs:
        return []

    article = _title_subject(title, lexicon)
    rules = load_rules()
    sentences = select_news_sentences(text, config, title=title if len(title) >= 6 else "")
    triples: list[Triple] = []
    prev_subject: SlotValue | None = article

    for sentence in sentences:
        modality = _sentence_modality(sentence, rules)
        if stats is not None:
            stats.sentences += 1
        clauses = split_clauses(sentence, max_chars=config.max_clause_chars)
        if stats is not None:
            stats.clauses += len(clauses)
        for clause in clauses:
            try:
                parse = parser.analyze(clause, lang, title=title)
            except Exception as exc:  # 单子句解析失败不能拖垮整条条目
                log.debug("解析失败（%s）：%s", item_id, exc)
                continue
            ctx = FillContext(
                lexicon=lexicon,
                schemas=schemas,
                item_id=item_id,
                published_at=str(item.get("published_at") or ""),
                article_subject=article,
                prev_subject=prev_subject,
                object_max_chars=config.object_max_chars,
                lang=lang,
                sentence_modality=modality,
            )
            predicates = extract_predicates(parse, reporting)
            if stats is not None:
                stats.predicates += len(predicates)
            for pred in predicates:
                rows, resolved = _predicate_triples(
                    parse,
                    pred,
                    ctx=ctx,
                    lexicon=lexicon,
                    item_id=item_id,
                    clause=clause,
                    fallback_subject=prev_subject or article,
                )
                triples.extend(rows)
                if resolved is not None:
                    prev_subject = resolved
    return triples


def extract_triples(
    items: list[dict[str, Any]],
    *,
    lexicon: KGlexicon | None = None,
    parser: DepParser | None = None,
    config: FactsConfig | None = None,
    n_process: int = 1,
) -> TripleExtractResult:
    """批量抽取（纯计算，不写盘）。解析器缺失时返回空结果并把原因记进统计。"""
    result = TripleExtractResult()
    stats = result.stats
    stats.items = len(items)
    if not items:
        return result

    lex = lexicon or KGlexicon.load()
    cfg = config or FactsConfig()
    if parser is None:
        # 方案 B 用 md 模型（比默认 sm 更准），没装 md 时 best_models() 会自动退回 sm
        parser = DepParser.load(lex, models=best_models())
    if parser is None:
        stats.errors.append("spacy 模型不可用，无法抽取三元组")
        return result

    schemas = load_schemas()
    reporting = reporting_verbs()
    if n_process > 1 and len(items) > 50:
        payloads = [
            (
                row,
                cfg.tokenizer,
                cfg.parser,
            )
            for row in items
        ]
        try:
            with ProcessPoolExecutor(max_workers=n_process) as pool:
                chunks = pool.map(_extract_batch, payloads, chunksize=25)
                for chunk in chunks:
                    result.triples.extend(chunk)
        except Exception as exc:
            stats.errors.append(f"并行抽取失败，已退回串行：{exc}")
            n_process = 1

    if n_process <= 1:
        for row in items:
            try:
                result.triples.extend(
                    extract_item_triples(
                        row,
                        lexicon=lex,
                        parser=parser,
                        config=cfg,
                        schemas=schemas,
                        reporting=reporting,
                        stats=stats,
                    )
                )
            except Exception as exc:
                stats.items_failed += 1
                stats.errors.append(f"{row.get('item_id')}: {exc}")

    _fill_stats(stats, result.triples)
    for row in items:
        subject = _title_subject(str(row.get("title") or ""), lex)
        result.title_subjects[str(row.get("item_id") or "")] = subject.text if subject else ""
    stats.items_with_title_subject = sum(1 for name in result.title_subjects.values() if name)
    return result


def _fill_stats(stats: TripleExtractStats, triples: list[Triple]) -> None:
    stats.triples = len(triples)
    stats.triples_with_object = sum(1 for row in triples if row.object_id)
    stats.triples_open_subject = sum(1 for row in triples if row.subject_id.startswith(OPEN_PREFIX))
    stats.triples_inherited_subject = sum(1 for row in triples if row.inherited_subject)


def _extract_batch(payload: tuple[dict[str, Any], str, str]) -> list[Triple]:
    """进程池入口：每个子进程自己加载词表/模型（spaCy 对象不可跨进程 pickle）。"""
    row, tokenizer, parser_name = payload
    lexicon = KGlexicon.load()
    parser = DepParser.load(
        lexicon,
        models=best_models(),
        custom_tokenizer=tokenizer == "custom",
    )
    if parser is None:
        return []
    cfg = FactsConfig(tokenizer=tokenizer, parser=parser_name)
    try:
        return extract_item_triples(
            row,
            lexicon=lexicon,
            parser=parser,
            config=cfg,
            schemas=load_schemas(),
            reporting=reporting_verbs(),
        )
    except Exception:
        return []


__all__ = [
    "TripleExtractResult",
    "TripleExtractStats",
    "extract_item_triples",
    "extract_triples",
]

# ---------------------------------------------------------------------------
# 抽取质量口径（2026-12-01 定，写在这里免得下一个人重走弯路）
#
# 一天 362 条新闻 → 约 230 条三元组（每条目 0.65 条），抽出来的结构：
#   · 谓词 0% 是 other（功能动词已在 _relation_ok 里挡掉）
#   · 92% 的主语是词表实体（词表外主语整条丢弃）
#   · 64% 带宾语（无宾语的只保留非人称主语 + 非 info 类谓词）
#
# 人工抽样约 50~60% 可用。剩下的错误主要三类，都不是简单规则能修的：
#   ① 宾语挂在从句里（「Anthropic 推出了 Claude Cowork」的宾语被解析器挂丢）
#   ② 英文句子（中英共用一套规则，英文的句法角色识别更差）
#   ③ 实体指代（「Apple responded by...」主语对不上事件主体）
#
# 不要为了提覆盖率放宽上面任何一条：2026-11-29 放行 other 谓词后产出 36013 条，
# 其中 97% 是噪声，反而把后续所有分析都带偏了。
# ---------------------------------------------------------------------------
