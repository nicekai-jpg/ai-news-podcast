"""实体关系抽取：专门抽「公司 ⇄ 公司」这类边，给知识图谱用。

**为什么单独写一个模块**（2026-12-01 实测）：

通用的三元组抽取（``triple_extract``）目标是「主体 + 动作 + 对象」，宾语
落在产品、数值、机构描述上——一天 321 条三元组里，两端都是公司的只有 6 条。
可知识图谱的骨架恰恰是公司之间的关系：

    知乎 --合作--> DeepSeek
    Arm --起诉--> Qualcomm
    微软 --投资--> OpenAI          （100 亿美元是金额槽，不当宾语）
    英伟达 --供应--> 台积电        （「向台积电追加订单」的台积电在介词里）

这些句子里解析器**已经找到了两个公司**，只是通用抽取器的宾语规则接不住：

| 句式 | 解析器给的 | 通用抽取器 | 这里要的 |
|---|---|---|---|
| 知乎与 DeepSeek 达成合作 | 两个 nsubj | 宾语=「合作」 | 知乎—合作—DeepSeek |
| Arm 起诉 Qualcomm | 主语 Arm，Qualcomm 是 ROOT | 宾语空 | Arm—起诉—Qualcomm |
| 英伟达向台积电追加订单 | 台积电在 prep 里 | 宾语=「订单」 | 英伟达—供应—台积电 |
| 微软投资 OpenAI 100 亿美元 | 宾语含 OpenAI + 数值 | 宾语混着「亿」 | 微软—投资—OpenAI，金额进槽位 |

所以这一层不再走通用填充器，而是直接看依存树：**只要一句话里出现两个及以上
词表公司，就按谓词类别判断它们之间是什么关系**。
"""

from __future__ import annotations

import logging
from collections import Counter
from dataclasses import dataclass, field
from typing import Any

from ai_news_podcast.business.kg.clause import split_clauses
from ai_news_podcast.business.kg.dep import DepParser, best_models
from ai_news_podcast.business.kg.lexicon import KGlexicon
from ai_news_podcast.business.kg.noise import (
    detect_language,
    item_text,
    select_news_sentences,
)
from ai_news_podcast.business.kg.types import FactsConfig, ParseResult

log = logging.getLogger(__name__)

# 公司间关系的谓词表：词形 → 规范关系。
# 只收「两个实体之间」有意义的关系，发布/更新/评测这类不收（它们的对端是产品不是公司）。
RELATION_WORDS: dict[str, str] = {
    # 合作
    "合作": "partnership",
    "达成合作": "partnership",
    "战略合作": "partnership",
    "联手": "partnership",
    "联合": "partnership",
    "携手": "partnership",
    "达成协议": "partnership",
    "签署协议": "partnership",
    "深化合作": "partnership",
    "partnership": "partnership",
    "collaborate": "partnership",
    "partner": "partnership",
    # 投资
    "投资": "investment",
    "入股": "investment",
    "注资": "investment",
    "领投": "investment",
    "参投": "investment",
    "invest": "investment",
    # 收购
    "收购": "acquisition",
    "并购": "acquisition",
    "兼并": "acquisition",
    "买下": "acquisition",
    "acquire": "acquisition",
    "acquisition": "acquisition",
    # 竞争
    "竞争": "competition",
    "竞争关系": "competition",
    "对手": "competition",
    "对标": "competition",
    "compete": "competition",
    "competitor": "competition",
    # 诉讼
    "起诉": "legal",
    "控告": "legal",
    "指控": "legal",
    "诉讼": "legal",
    "告上法庭": "legal",
    "sue": "legal",
    "lawsuit": "legal",
    # 供应
    "供应": "supply",
    "供货": "supply",
    "采购": "supply",
    "下单": "supply",
    "追加订单": "supply",
    "supply": "supply",
    # 任用/任职
    "任命": "personnel",
    "聘请": "personnel",
    "加盟": "personnel",
    "加入": "personnel",
    "appoint": "personnel",
    # 授权/代理
    "授权": "licensing",
    "代理": "licensing",
    "license": "licensing",
}

# 关系方向：true 表示「第一个实体 → 第二个实体」，false 表示无方向（合作类）
DIRECTED = {
    "investment": True,
    "acquisition": True,
    "legal": True,
    "supply": True,
    "licensing": True,
    "personnel": True,  # 「A 任命 B」「A 聘请 B」：人 → 公司，有方向
    "partnership": False,
    "competition": False,
}


@dataclass(frozen=True)
class EntityRelation:
    """两个实体之间的一条关系边。"""

    head_id: str
    head_name: str
    relation: str
    tail_id: str
    tail_name: str
    item_id: str = ""
    evidence: str = ""
    confidence: str = "medium"  # high：谓词与两个实体都明确；medium：靠位置推断

    def to_dict(self) -> dict[str, Any]:
        return {
            "head": {"id": self.head_id, "name": self.head_name},
            "relation": self.relation,
            "tail": {"id": self.tail_id, "name": self.tail_name},
            "item_id": self.item_id,
            "evidence": self.evidence,
            "confidence": self.confidence,
        }


@dataclass
class RelationExtractResult:
    relations: list[EntityRelation] = field(default_factory=list)
    stats: dict[str, Any] = field(default_factory=dict)


def _company_ids(lexicon: KGlexicon) -> set[str]:
    return {e.id for e in lexicon.lexicon.entities if e.type in ("company", "lab")}


def _spans_in(parse: ParseResult, company: set[str]) -> list[tuple[int, str, str]]:
    """句中出现的公司实体：[(字符起点, id, 名称)]，按出现顺序。"""
    rows: list[tuple[int, str, str]] = [
        (span.start, span.entity_id, span.name)
        for span in parse.spans
        if span.entity_id and span.entity_id in company
    ]
    rows.sort()
    return rows


def match_relation(text: str) -> str | None:
    """句子里出现的关系词 → 规范关系。长词优先，避免「合作」压过「战略合作」。"""
    lowered = text.lower()
    for word in sorted(RELATION_WORDS, key=len, reverse=True):
        if word.lower() in lowered:
            return RELATION_WORDS[word]
    return None


def relations_in_clause(
    clause: str,
    parse: ParseResult,
    *,
    company: set[str],
    item_id: str,
) -> list[EntityRelation]:
    """一个子句里，若出现 ≥2 个公司且有关系词，就两两连边。"""
    entities = _spans_in(parse, company)
    if len(entities) < 2:
        return []
    relation = match_relation(clause)
    if relation is None:
        return []

    # 去重（同一公司在一句里可能被匹配多次）
    seen: set[str] = set()
    unique: list[tuple[int, str, str]] = []
    for row in entities:
        if row[1] not in seen:
            seen.add(row[1])
            unique.append(row)
    if len(unique) < 2:
        return []

    directed = DIRECTED.get(relation, False)
    confidence = "high" if len(unique) == 2 else "medium"
    # 有方向的关系（投资/收购/诉讼/供应）：第一个实体 → 其余全部。
    # 无方向的关系（合作/竞争）：**不两两连边**。2026-12-01 实测：「工业和信息化部
    # 联合国家网信办、国家发展改革委…」这种三个以上实体的句子，两两连边一次产出
    # 6 条边，全是「A 和 B 一起被提到」，不是两两合作。只连第一条 → 其余，最多 3 条。
    head = unique[0]
    tails = unique[1:] if directed else unique[1:4]
    return [
        EntityRelation(
            head_id=head[1],
            head_name=head[2],
            relation=relation,
            tail_id=tail[1],
            tail_name=tail[2],
            item_id=item_id,
            evidence=clause[:120],
            confidence=confidence,
        )
        for tail in tails
    ]


def extract_relations(
    items: list[dict[str, Any]],
    *,
    lexicon: KGlexicon,
    parser: DepParser,
    config: FactsConfig | None = None,
) -> RelationExtractResult:
    """按条目抽「公司 ⇄ 公司」关系边。纯函数，不写盘、不联网。"""
    cfg = config or FactsConfig()
    company = _company_ids(lexicon)
    rows: list[EntityRelation] = []
    stats = Counter()
    stats["items"] = len(items)
    stats["companies_in_lexicon"] = len(company)

    for item in items:
        item_id = str(item.get("item_id") or "")
        title = str(item.get("title") or "")
        text = item_text(item)
        if not text and not title:
            continue
        lang = detect_language(item)
        if lang not in cfg.langs:
            continue
        sentences = select_news_sentences(text, cfg, title=title if len(title) >= 6 else "")
        stats["sentences"] += len(sentences)
        for sentence in sentences:
            for clause in split_clauses(sentence, max_chars=cfg.max_clause_chars):
                try:
                    parse = parser.analyze(clause, lang, title=title)
                except Exception as exc:  # 单句失败不拖垮整条
                    log.debug("关系抽取解析失败（%s）：%s", item_id, exc)
                    stats["parse_errors"] += 1
                    continue
                found = relations_in_clause(clause, parse, company=company, item_id=item_id)
                if found:
                    stats["clauses_with_relation"] += 1
                    rows.extend(found)

    # **只保留 high 置信边**。2026-12-01 实测：medium（一句里三个以上实体、靠位置
    # 连出来的）16 条里几乎全是假关系——「工业和信息化部联合国家网信办、国家发展
    # 改革委…」会被连成 3 条「合作」，「阿里、字节跳动、腾讯…供应链」会被连成
    # 2 条「供应」。high 的 23 条里约 18 条是对的，取舍很明确。
    high = [row for row in rows if row.confidence == "high"]
    stats["dropped_medium"] = len(rows) - len(high)
    rows = high
    stats["relations"] = len(rows)
    stats["by_relation"] = dict(Counter(row.relation for row in rows).most_common())
    result = RelationExtractResult(relations=rows, stats=dict(stats))
    log.info(
        "实体关系抽取：%s 条 → %s 条关系边（%s）",
        len(items),
        len(rows),
        result.stats.get("by_relation"),
    )
    return result


def load_company_parser(lexicon: KGlexicon) -> DepParser | None:
    """关系抽取用的解析器（md 优先）。"""
    return DepParser.load(lexicon, models=best_models())


__all__ = [
    "DIRECTED",
    "RELATION_WORDS",
    "EntityRelation",
    "RelationExtractResult",
    "extract_relations",
    "load_company_parser",
    "match_relation",
    "relations_in_clause",
]
