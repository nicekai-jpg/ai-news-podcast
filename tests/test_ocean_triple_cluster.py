"""Stage 2 方案 B：三元组聚类（cluster_by_triples）的行为。

测的是「条目 + 三元组 → 事件簇」这一层的分组逻辑，不依赖 spaCy：
三元组由构造器直接给出，抽取器在 test_ocean_triple_extract.py 里单独测。
"""

from __future__ import annotations

from ai_news_podcast.business.kg.triple_cluster import (
    OPEN_PREFIX,
    Triple,
    cluster_by_triples,
)
from tests.test_ocean_support import make_item


def _triple(
    item_id: str,
    subject_id: str = "openai",
    subject_name: str = "OpenAI",
    predicate: str = "release",
    object_id: str = "gpt-5",
    object_name: str = "GPT-5",
) -> Triple:
    return Triple(
        subject_id=subject_id,
        subject_name=subject_name,
        predicate=predicate,
        predicate_raw=predicate,
        item_id=item_id,
        object_id=object_id,
        object_name=object_name,
    )


def _items(*specs: tuple[str, str]) -> list:
    return [make_item(title=title, item_id=item_id) for item_id, title in specs]


def _by_item(outcome) -> dict[str, int]:
    """item_id -> 所在簇的簇序号（同簇的条目得到同一个数）。"""
    mapping: dict[str, int] = {}
    for index, cluster in enumerate(outcome.clusters):
        for item_id in cluster.item_ids:
            mapping[item_id] = index
    return mapping


class TestClusterByTriples:
    def test_same_strong_key_merges(self) -> None:
        """两条条目抽出同一个（主语, 谓词, 宾语）→ 合成一个事件。"""
        items = _items(("i1", "OpenAI 发布 GPT-5"), ("i2", "OpenAI GPT-5 正式上线"))
        triples = [_triple("i1"), _triple("i2")]

        outcome = cluster_by_triples(items, triples)

        assert len(outcome.clusters) == 1
        assert outcome.clusters[0].item_ids == ["i1", "i2"]
        assert outcome.clusters[0].degraded is False

    def test_same_weak_key_merges_when_object_missing(self) -> None:
        """主语 + 谓词相同、**都没有宾语** → 按弱键合成一个事件。

        注意：宾语不同时不合并（见下一条）——聚太松会把不同产品发布并成一件。
        """
        items = _items(("i1", "OpenAI 发布了东西"), ("i2", "OpenAI 又发布了东西"))
        triples = [
            _triple("i1", object_id="", object_name=""),
            _triple("i2", object_id="", object_name=""),
        ]

        outcome = cluster_by_triples(items, triples)

        assert len(outcome.clusters) == 1
        assert outcome.clusters[0].size == 2

    def test_different_object_stays_apart(self) -> None:
        """同主体同谓词但宾语不同（两条不同产品）→ 必须是两个事件。

        这是 2026-11-29 调整后的语义：口径从「弱键一律合并」收紧为
        「弱键只在没有宾语时合并」，防止同一天多条发布被压成一条。
        """
        items = _items(("i1", "OpenAI 发布 GPT-5"), ("i2", "OpenAI 发布订阅计划"))
        triples = [
            _triple("i1", object_id="gpt-5"),
            _triple("i2", object_id="openai-pro"),
        ]

        outcome = cluster_by_triples(items, triples)

        mapping = _by_item(outcome)
        assert mapping["i1"] != mapping["i2"]

    def test_same_subject_different_predicate_stays_apart(self) -> None:
        """同一主体但谓词不同（发布 vs 裁员）→ 必须是两个事件。

        这条是方案 B 相对 A 方案的核心卖点，也是反向用例：
        如果把 union 条件写成「只看主语」，这里会红。
        """
        items = _items(("i1", "OpenAI 发布 GPT-5"), ("i2", "OpenAI 裁员 300 人"))
        triples = [
            _triple("i1", predicate="release", object_id="gpt-5"),
            _triple("i2", predicate="layoff", object_id=""),
        ]

        outcome = cluster_by_triples(items, triples)

        assert len(outcome.clusters) == 2
        assert {cluster.size for cluster in outcome.clusters} == {1}

    def test_different_subject_stays_apart(self) -> None:
        """不同主体、同样的谓词和宾语形状 → 不能合并。"""
        items = _items(("i1", "OpenAI 发布 GPT-5"), ("i2", "谷歌发布新模型"))
        triples = [
            _triple("i1"),
            _triple("i2", subject_id="google", subject_name="谷歌", object_id="gemini"),
        ]

        outcome = cluster_by_triples(items, triples)

        mapping = _by_item(outcome)
        assert mapping["i1"] != mapping["i2"]

    def test_item_without_triples_becomes_degraded_event(self) -> None:
        """抽不到三元组的条目单独成事件，标 degraded，不丢覆盖。"""
        items = _items(("i1", "OpenAI 发布 GPT-5"), ("i2", "某公司完成新一轮融资"))

        outcome = cluster_by_triples(items, [_triple("i1")])

        degraded = [cluster for cluster in outcome.clusters if cluster.degraded]
        assert len(degraded) == 1
        assert degraded[0].item_ids == ["i2"]
        assert outcome.stats["items_degraded"] == 1

    def test_open_entities_can_merge(self) -> None:
        """词表外实体（open: 前缀）现在也参与聚类。

        修订原因：实测 2026-11-25 当天 94% 的三元组主语是词表外实体，
        不放行的话几乎聚不出事件（覆盖率只剩 2%）。
        """
        items = _items(("i1", "某创业公司发布产品"), ("i2", "某创业公司发布新品"))
        key = f"{OPEN_PREFIX}某创业公司"
        triples = [
            _triple("i1", subject_id=key, subject_name="某创业公司", object_id="", object_name=""),
            _triple("i2", subject_id=key, subject_name="某创业公司", object_id="", object_name=""),
        ]

        outcome = cluster_by_triples(items, triples)

        assert len(outcome.clusters) == 1
        assert outcome.clusters[0].degraded is False

    def test_representative_prefers_richer_triples(self) -> None:
        """簇内代表条目：三元组更多的那条优先（同键下比较）。"""
        items = _items(("i1", "标题 A"), ("i2", "标题 B"))
        triples = [
            _triple("i1"),
            _triple("i2"),
            _triple("i2", predicate="pricing"),
        ]

        outcome = cluster_by_triples(items, triples)

        assert len(outcome.clusters) == 1
        assert outcome.clusters[0].representative_item_id == "i2"

    def test_stats_report_coverage(self) -> None:
        """统计里的 coverage = 有可用三元组的条目 ÷ 全部条目。"""
        items = _items(("i1", "a"), ("i2", "b"), ("i3", "c"))

        outcome = cluster_by_triples(items, [_triple("i1")])

        assert outcome.stats["items"] == 3
        assert outcome.stats["items_with_usable_triples"] == 1
        assert outcome.stats["coverage"] == round(1 / 3, 4)

    def test_degraded_limit_configurable(self) -> None:
        """降级事件数量受 cluster.triples.max_items_without_triples 限制。"""
        items = _items(("i1", "a"), ("i2", "b"), ("i3", "c"))
        config = {"cluster": {"triples": {"max_items_without_triples": 1}}}

        outcome = cluster_by_triples(items, [], config=config)

        assert len(outcome.clusters) == 1
        assert outcome.stats["degraded_dropped"] == 2

    def test_empty_input(self) -> None:
        outcome = cluster_by_triples([], [])

        assert outcome.clusters == []
        assert outcome.stats == {}


class TestNoGiantCluster:
    """反向用例：一个条目绝不能同时出现在多个事件里，也不能把别人的事件粘起来。

    2026-11-25 实测踩到的坑：用并查集做连通分量时，545 条里 436 条被串成
    一个巨型簇（一篇新闻平均抽 72 条三元组，正文顺带提到谁就连上谁）。
    改成「每条条目只投给它最强的那一个键」后，巨型簇消失。

    这里的断言写法刻意选成**结构性**的（一条目只能在一个簇里），不依赖
    标题主体兜底是否命中——否则实现一改，用例就测不出问题了。
    """

    def test_item_appears_in_exactly_one_cluster(self) -> None:
        items = _items(
            ("i1", "Anthropic 完成新融资"),
            ("i2", "OpenAI 发布新模型"),
            ("i3", "英伟达财报再创新高，顺带提到 Anthropic 与 OpenAI 的动作"),
        )
        triples = [
            _triple(
                "i1",
                subject_id="anthropic",
                subject_name="Anthropic",
                predicate="funding",
                object_id="100m",
                object_name="1 亿美元",
            ),
            _triple(
                "i2",
                subject_id="openai",
                subject_name="OpenAI",
                predicate="release",
                object_id="gpt-5",
                object_name="GPT-5",
            ),
            _triple(
                "i3",
                subject_id="nvidia",
                subject_name="英伟达",
                predicate="info",
                object_id="q3",
                object_name="Q3 财报",
            ),
            # 完整强键的「顺带提到」——并查集式实现就是被这种三元组连成巨簇的
            _triple(
                "i3",
                subject_id="anthropic",
                subject_name="Anthropic",
                predicate="funding",
                object_id="100m",
                object_name="1 亿美元",
            ),
            _triple(
                "i3",
                subject_id="openai",
                subject_name="OpenAI",
                predicate="release",
                object_id="gpt-5",
                object_name="GPT-5",
            ),
        ]

        outcome = cluster_by_triples(items, triples)

        seen: dict[str, int] = {}
        for index, cluster in enumerate(outcome.clusters):
            for item_id in cluster.item_ids:
                assert item_id not in seen, (
                    f"{item_id} 同时出现在簇 {seen[item_id]} 和簇 {index} 里——"
                    "这就是巨簇的前兆，说明条目被投给了多个键"
                )
                seen[item_id] = index
        # 每个条目都必须落进某个簇（不能凭空消失）
        assert set(seen) == {"i1", "i2", "i3"}
