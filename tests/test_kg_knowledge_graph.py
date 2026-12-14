"""知识图谱（knowledge_graph）：建图、增量合并、滚动保留、查询接口。"""

from __future__ import annotations

from pathlib import Path

from ai_news_podcast.business.kg.knowledge_graph import (
    EDGE_COOCCUR,
    EDGE_MENTION,
    EDGE_RELATION,
    GraphEdge,
    GraphNode,
    KnowledgeGraph,
    build_day_graph,
    edge_stats,
    edge_status,
    load_graph,
    merge_day_graph,
    save_graph,
)


def _event(event_id: str, subjects: list[tuple[str, str]], *, day: str = "") -> dict:
    return {
        "event_id": event_id,
        "representative_title": f"事件 {event_id}",
        "labels": {
            "subjects": [{"id": sid, "name": name, "type": "company"} for sid, name in subjects]
        },
    }


def _relation(
    head: str,
    rel: str,
    tail: str,
    head_name: str = "",
    tail_name: str = "",
    *,
    item_id: str = "",
    evidence: str = "",
    published_at: str = "",
) -> dict:
    return {
        "head": {"id": head, "name": head_name or head},
        "tail": {"id": tail, "name": tail_name or tail},
        "relation": rel,
        "confidence": "high",
        "item_id": item_id,
        "evidence": evidence,
        "published_at": published_at,
    }


class TestBuildDayGraph:
    def test_mention_edges_from_subjects(self) -> None:
        events = [_event("e1", [("openai", "OpenAI")]), _event("e2", [("openai", "OpenAI")])]

        graph = build_day_graph(events, day="2026-11-29")

        mentions = [e for e in graph.edges.values() if e.edge_type == EDGE_MENTION]
        assert len(mentions) == 2
        assert graph.nodes["openai"].mentions == 2
        assert set(graph.events_of("openai")) == {"e1", "e2"}

    def test_cooccur_edges_between_subjects(self) -> None:
        """同一事件里的两个实体连一条共现边，且无方向（按 id 排序归一）。"""
        events = [_event("e1", [("nvidia", "NVIDIA"), ("amd", "AMD")])]

        graph = build_day_graph(events, day="2026-11-29")

        cooc = [e for e in graph.edges.values() if e.edge_type == EDGE_COOCCUR]
        assert len(cooc) == 1
        assert (cooc[0].head_id, cooc[0].tail_id) == ("amd", "nvidia"), "共现边应按 id 排序归一"

    def test_cooccur_is_order_independent(self) -> None:
        """两种顺序建出同一条共现边（否则同一对实体会存两条边）。

        只比共现边：mention 边的 tail 是 event_id，两天的 event_id 本来就不同。
        """
        g1 = build_day_graph([_event("e1", [("amd", "A"), ("nvidia", "N")])], day="d1")
        g2 = build_day_graph([_event("e2", [("nvidia", "N"), ("amd", "A")])], day="d2")

        def cooc_keys(graph):
            return {key for key, edge in graph.edges.items() if edge.edge_type == EDGE_COOCCUR}

        assert cooc_keys(g1) == cooc_keys(g2)

    def test_relation_edges(self) -> None:
        events = [_event("e1", [("arm", "Arm"), ("qualcomm", "Qualcomm")])]
        relations = [_relation("arm", "legal", "qualcomm", "Arm", "Qualcomm")]

        graph = build_day_graph(events, relations=relations, day="2026-11-29")

        rel = [e for e in graph.edges.values() if e.edge_type == EDGE_RELATION]
        assert len(rel) == 1
        assert rel[0].relation == "legal"
        assert rel[0].head_id == "arm"

    def test_subject_without_id_is_skipped(self) -> None:
        """没有 id 的实体（词表外）不进图：同名不同司会污染节点。"""
        events = [
            {
                "event_id": "e1",
                "labels": {"subjects": [{"id": "", "name": "某创业公司", "type": "company"}]},
            }
        ]

        graph = build_day_graph(events, day="d1")

        assert graph.nodes == {}

    def test_empty_input(self) -> None:
        graph = build_day_graph([], day="d1")

        assert graph.nodes == {}
        assert graph.edges == {}


class TestIncrementalMerge:
    def test_mentions_accumulate_across_days(self, tmp_path: Path) -> None:
        g1 = build_day_graph([_event("e1", [("openai", "OpenAI")])], day="2026-11-28")
        merge_day_graph(tmp_path, g1, keep_days=90, today="2026-11-28")
        g2 = build_day_graph([_event("e2", [("openai", "OpenAI")])], day="2026-11-29")
        stats = merge_day_graph(tmp_path, g2, keep_days=90, today="2026-11-29")

        assert stats["nodes"] == 1
        loaded = load_graph(tmp_path)
        assert loaded.nodes["openai"].mentions == 2
        assert loaded.nodes["openai"].first_seen == "2026-11-28"
        assert loaded.nodes["openai"].last_seen == "2026-11-29"

    def test_relation_count_accumulates(self, tmp_path: Path) -> None:
        """同一关系被两天提到 → count=2，进入 confirmed_relations。"""
        for day in ("2026-11-28", "2026-11-29"):
            g = build_day_graph(
                [_event(f"e{day}", [("arm", "Arm"), ("qualcomm", "Qualcomm")])],
                relations=[_relation("arm", "legal", "qualcomm")],
                day=day,
            )
            merge_day_graph(tmp_path, g, keep_days=90, today=day)

        loaded = load_graph(tmp_path)
        confirmed = loaded.confirmed_relations(min_count=2)
        assert len(confirmed) == 1
        assert confirmed[0].count == 2

    def test_single_mention_relation_not_confirmed(self, tmp_path: Path) -> None:
        g = build_day_graph(
            [_event("e1", [("arm", "Arm"), ("qualcomm", "Qualcomm")])],
            relations=[_relation("arm", "legal", "qualcomm")],
            day="2026-11-29",
        )
        merge_day_graph(tmp_path, g, keep_days=90, today="2026-11-29")

        loaded = load_graph(tmp_path)
        assert loaded.confirmed_relations(min_count=2) == []


class TestRetention:
    def test_prune_removes_old_edges(self) -> None:
        graph = KnowledgeGraph()
        graph.add_mention("a", "A", "e1", day="2026-01-01")
        graph.add_mention("b", "B", "e2", day="2026-03-30")

        removed = graph.prune(keep_days=30, today="2026-04-01")

        assert removed == 1
        remaining = {edge.day for edge in graph.edges.values()}
        assert remaining == {"2026-03-30"}

    def test_prune_keeps_nodes(self) -> None:
        """节点不删（只有几百个），只删边。"""
        graph = KnowledgeGraph()
        graph.add_mention("a", "A", "e1", day="2026-01-01")

        graph.prune(keep_days=30, today="2026-04-01")

        assert "a" in graph.nodes

    def test_prune_zero_keeps_everything(self) -> None:
        graph = KnowledgeGraph()
        graph.add_mention("a", "A", "e1", day="2026-01-01")

        assert graph.prune(keep_days=0, today="2026-04-01") == 0
        assert len(graph.edges) == 1


class TestQueries:
    def test_centrality_orders_by_mentions(self) -> None:
        graph = KnowledgeGraph()
        for index in range(3):
            graph.add_mention("nvidia", "NVIDIA", f"e{index}", day="d1")
        graph.add_mention("amd", "AMD", "e9", day="d1")

        top = graph.centrality(top_k=1)

        assert top == [("nvidia", 3)]

    def test_events_of_returns_all_events(self) -> None:
        graph = KnowledgeGraph()
        graph.add_mention("openai", "OpenAI", "e1", day="d1")
        graph.add_mention("openai", "OpenAI", "e2", day="d1")

        assert set(graph.events_of("openai")) == {"e1", "e2"}

    def test_events_of_unknown_node_is_empty(self) -> None:
        graph = KnowledgeGraph()

        assert graph.events_of("nope") == []


class TestPersistence:
    def test_roundtrip(self, tmp_path: Path) -> None:
        graph = build_day_graph(
            [_event("e1", [("openai", "OpenAI"), ("nvidia", "NVIDIA")])],
            relations=[_relation("openai", "partnership", "nvidia")],
            day="2026-11-29",
        )

        save_graph(tmp_path, graph)
        loaded = load_graph(tmp_path)

        assert set(loaded.nodes) == {"openai", "nvidia"}
        assert {e.edge_type for e in loaded.edges.values()} == {
            EDGE_MENTION,
            EDGE_COOCCUR,
            EDGE_RELATION,
        }

    def test_load_missing_dir_returns_empty(self, tmp_path: Path) -> None:
        assert load_graph(tmp_path / "nope").nodes == {}

    def test_load_corrupt_file_does_not_raise(self, tmp_path: Path) -> None:
        """图文件损坏时从空图开始，不能让整条流水线挂掉。"""
        root = tmp_path / "graph"
        root.mkdir()
        (root / "nodes.json").write_text("{ not json", encoding="utf-8")

        assert load_graph(tmp_path).nodes == {}


class TestEdgeStats:
    def test_stats_counts_by_type(self) -> None:
        graph = build_day_graph(
            [_event("e1", [("a", "A"), ("b", "B")])],
            relations=[_relation("a", "partnership", "b")],
            day="d1",
        )

        stats = edge_stats(graph)

        assert stats["nodes"] == 2
        assert stats["edges_by_type"][EDGE_MENTION] == 2
        assert stats["edges_by_type"][EDGE_COOCCUR] == 1
        assert stats["edges_by_type"][EDGE_RELATION] == 1

    def test_confirmed_relation_counted_separately(self) -> None:
        graph = KnowledgeGraph()
        graph.add_relation("a", "A", "b", "B", "legal", day="d1")
        graph.add_relation("a", "A", "b", "B", "legal", day="d1")

        stats = edge_stats(graph)

        assert stats["relations_confirmed"] == 1


class TestSerialization:
    def test_node_roundtrip(self) -> None:
        node = GraphNode("id1", "名称", "company", "d1", "d2", 5)

        assert GraphNode.from_dict(node.to_dict()) == node

    def test_edge_roundtrip(self) -> None:
        edge = GraphEdge(EDGE_RELATION, "a", "b", "d1", "legal", "e1", 3)

        assert GraphEdge.from_dict(edge.to_dict()) == edge


class TestTaxonomyNodes:
    def test_include_taxonomy_adds_tech_nodes(self) -> None:
        """实验开关：tech_stack/topics 也变成节点，默认关闭时图不变。"""
        event = _event("e1", [("nvidia", "NVIDIA")])
        event["labels"]["tech_stack"] = ["llm", "chip"]
        event["labels"]["topics"] = ["technology"]

        plain = build_day_graph([event], day="2026-11-29")
        with_tax = build_day_graph([event], day="2026-11-29", include_taxonomy=True)

        assert set(plain.nodes) == {"nvidia"}
        assert {"tax:tech_stack:llm", "tax:tech_stack:chip", "tax:topics:technology"} <= set(
            with_tax.nodes
        )
        assert with_tax.nodes["tax:tech_stack:llm"].kind == "tech"
        assert "e1" in with_tax.events_of("tax:tech_stack:llm")

    def test_taxonomy_nodes_not_in_cooccur(self) -> None:
        """tax 节点只连 mention + 低权重关系边，不进共现——防止图被连成完全图。"""
        event = _event("e1", [("nvidia", "NVIDIA")])
        event["labels"]["tech_stack"] = ["llm"]

        graph = build_day_graph([event], day="2026-11-29", include_taxonomy=True)

        cooccur = [e for e in graph.edges.values() if e.edge_type == EDGE_COOCCUR]
        assert cooccur == []
        relations = [e for e in graph.edges.values() if e.edge_type == EDGE_RELATION]
        assert len(relations) == 1
        assert relations[0].relation == "tech_context"


class TestObjectNodes:
    def test_real_product_node_from_lexicon(self) -> None:
        """对象词典命中的模型/产品也变成节点，默认不传时图不变。"""
        event = _event("e1", [("nvidia", "NVIDIA")])
        event["representative_title"] = "NVIDIA 发布 Gemini 4 模型"
        objects = [{"id": "gemini-4", "name": "Gemini 4", "aliases": ["Gemini 4"], "type": "model"}]

        plain = build_day_graph([event], day="2026-11-29")
        with_obj = build_day_graph([event], day="2026-11-29", object_defs=objects)

        assert set(plain.nodes) == {"nvidia"}
        assert "obj:gemini-4" in with_obj.nodes
        assert with_obj.nodes["obj:gemini-4"].kind == "model"
        assert "e1" in with_obj.events_of("obj:gemini-4")


class TestEdgeDays:
    def test_days_accumulate_across_days_not_within(self) -> None:
        """同一天重复共现只记一天；跨天记两天。"""
        graph = KnowledgeGraph()
        for _ in range(5):
            graph.add_cooccur("a", "A", "b", "B", day="2026-11-29")
        key = next(k for k in graph.edges if k[0] == EDGE_COOCCUR)
        assert graph.edges[key].count == 5
        assert graph.edges[key].days == ("2026-11-29",)

        graph.add_cooccur("a", "A", "b", "B", day="2026-11-30")
        assert graph.edges[key].days == ("2026-11-29", "2026-11-30")

    def test_days_roundtrip(self) -> None:
        edge = GraphEdge(EDGE_RELATION, "a", "b", relation="partnership", days=("d1", "d2"))
        assert GraphEdge.from_dict(edge.to_dict()) == edge


class TestEdgeProvenance:
    """关系边要能回答「凭什么」：来源条目 + 引文 + 档位。"""

    def test_relation_edge_keeps_item_and_evidence(self) -> None:
        events = [_event("e1", [("arm", "Arm"), ("qualcomm", "Qualcomm")])]
        relations = [
            _relation(
                "arm",
                "legal",
                "qualcomm",
                "Arm",
                "Qualcomm",
                item_id="i1",
                evidence="Arm 起诉 Qualcomm",
            )
        ]
        graph = build_day_graph(events, relations=relations, day="2026-11-29")
        edge = next(e for e in graph.edges.values() if e.edge_type == EDGE_RELATION)
        assert edge.items == ("i1",)
        assert edge.evidence == "Arm 起诉 Qualcomm"
        assert edge.confidence == "high"

    def test_items_accumulate_and_cap_at_five(self) -> None:
        events = [_event("e1", [("arm", "Arm"), ("qualcomm", "Qualcomm")])]
        graph = build_day_graph(events, relations=[], day="2026-11-29")
        for index in range(7):
            graph.add_relation(
                "arm", "Arm", "qualcomm", "Qualcomm", "legal", day="2026-11-29", item_id=f"i{index}"
            )
        edge = next(e for e in graph.edges.values() if e.edge_type == EDGE_RELATION)
        assert edge.count == 7
        assert edge.items == ("i2", "i3", "i4", "i5", "i6")

    def test_old_edge_row_without_provenance_still_loads(self) -> None:
        edge = GraphEdge.from_dict(
            {"type": "relation", "head": "arm", "tail": "qualcomm", "relation": "legal"}
        )
        assert edge.items == ()
        assert edge.evidence == ""
        assert edge.confidence == ""


class TestEdgeTime:
    """边要能回答「什么时候开始的」——first_seen 取最早一条证据的报道时间。"""

    def test_first_seen_is_earliest_evidence(self) -> None:
        events = [_event("e1", [("arm", "Arm"), ("qualcomm", "Qualcomm")])]
        relations = [
            _relation(
                "arm",
                "legal",
                "qualcomm",
                item_id="i1",
                evidence="Arm 起诉 Qualcomm",
                published_at="2026-11-25T09:00:00+00:00",
            )
        ]
        graph = build_day_graph(events, relations=relations, day="2026-11-25")
        edge = next(e for e in graph.edges.values() if e.edge_type == EDGE_RELATION)
        assert edge.first_seen == "2026-11-25T09:00:00+00:00"
        assert edge.last_seen == "2026-11-25"

    def test_later_evidence_keeps_earliest_first_seen(self) -> None:
        events = [_event("e1", [("arm", "Arm"), ("qualcomm", "Qualcomm")])]
        graph = build_day_graph(events, relations=[], day="2026-11-25")
        graph.add_relation(
            "arm",
            "Arm",
            "qualcomm",
            "Qualcomm",
            "legal",
            day="2026-11-26",
            item_id="i2",
            published_at="2026-11-20T08:00:00+00:00",
        )
        edge = next(e for e in graph.edges.values() if e.edge_type == EDGE_RELATION)
        assert edge.first_seen == "2026-11-20T08:00:00+00:00"
        assert edge.last_seen == "2026-11-26"


class TestEdgesForEntity:
    def _graph(self) -> KnowledgeGraph:
        graph = KnowledgeGraph()
        graph.add_relation(
            "arm",
            "Arm",
            "qualcomm",
            "Qualcomm",
            "legal",
            day="2026-11-25",
            item_id="i1",
            evidence="Arm 起诉 Qualcomm",
            published_at="2026-11-20T10:00:00+00:00",
        )
        graph.add_relation(
            "nvidia",
            "NVIDIA",
            "tsmc",
            "TSMC",
            "supply",
            day="2026-11-24",
            item_id="i2",
            evidence="英伟达与台积电",
            published_at="2026-11-24T08:00:00+00:00",
        )
        return graph

    def test_returns_only_edges_touching_entity(self) -> None:
        rows = self._graph().edges_for_entity("arm")
        assert len(rows) == 1
        assert rows[0].tail_id == "qualcomm"

    def test_since_filters_old_edges(self) -> None:
        rows = self._graph().edges_for_entity("arm", since="2026-11-21")
        assert rows == []

    def test_sorted_by_first_seen(self) -> None:
        graph = self._graph()
        ids = [
            edge.head_id
            for edge in graph.edges_for_entity("nvidia") + graph.edges_for_entity("arm")
        ]
        assert ids == ["nvidia", "arm"]


class TestEdgeStatus:
    def _edge(self, last_seen: str) -> GraphEdge:
        return GraphEdge(
            edge_type=EDGE_RELATION,
            head_id="a",
            tail_id="b",
            relation="legal",
            first_seen="2026-11-20T00:00:00+00:00",
            last_seen=last_seen,
        )

    def test_recent_edge_is_active(self) -> None:
        assert edge_status(self._edge("2026-12-08"), today="2026-12-10") == "active"

    def test_old_edge_is_dormant(self) -> None:
        assert edge_status(self._edge("2026-11-25"), today="2026-12-10") == "dormant"

    def test_missing_last_seen_is_unknown(self) -> None:
        assert edge_status(self._edge(""), today="2026-12-10") == "unknown"
