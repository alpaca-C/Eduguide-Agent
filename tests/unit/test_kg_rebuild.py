# Tests for the evidence-anchored KG pipeline.
#
# Covers: textnormal helpers, window batching, the extractor's drop rules,
# and the graph's merge / direction / dedup behaviour.

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from src.documents.chunker import TextChunk
from src.knowledge.graph import ConceptNode, KnowledgeGraph, RelationEdge
from src.knowledge.pairing import RELATION_TYPES
from src.knowledge.textnorm import (
    classify_front_matter,
    is_front_matter,
    looks_like_toc,
    normalize_cjk,
    normalize_concept_name,
    verify_quote,
)


@pytest.fixture
def kg():
    """KnowledgeGraph in a temp dir (tmp_path is unusable in this sandbox)."""
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmpdir:
        yield KnowledgeGraph(db_path=str(Path(tmpdir) / "kg.db"))


# ========================================================================
# textnorm
# ========================================================================

class TestNormalizeCjk:
    def test_strips_spaces_between_cjk(self):
        assert normalize_cjk("电 磁 学") == "电磁学"

    def test_nfkc_fullwidth(self):
        assert normalize_cjk("ＡＢＣ１２３") == "ABC123"

    def test_removes_zero_width(self):
        assert normalize_cjk("静​电场") == "静电场"


class TestVerifyQuote:
    def test_verbatim_quote_passes(self):
        assert verify_quote("电磁学是普通物理学教程", "《电磁学》电磁学是普通物理学教程之一")

    def test_spaced_pdf_text_passes(self):
        # 《电磁学》 separates every character with a space
        assert verify_quote("静电场中的导体和电介质", "静 电 场 中 的 导 体 和 电 介 质")

    def test_paraphrase_fails(self):
        assert not verify_quote("电磁学是一本物理学教材", "电磁学是普通物理学教程")

    def test_short_quote_rejected(self):
        assert not verify_quote("电磁", "电磁学")


class TestNormalizeConceptName:
    @pytest.mark.parametrize("a,b", [
        ("关系 模型", "关系模型"),
        ("关系模型（Relational Model）", "关系模型"),
        ("Cauchy-Riemann方程", "cauchyriemann方程"),
        ("  TCP/IP  ", "tcpip"),
    ])
    def test_variants_collapse(self, a, b):
        assert normalize_concept_name(a) == normalize_concept_name(b)

    def test_distinct_names_stay_distinct(self):
        assert normalize_concept_name("导数") != normalize_concept_name("积分")


class TestFrontMatter:
    def _chunk(self, idx, text, chunk_id=None):
        return TextChunk(
            chunk_id=chunk_id or f"book.pdf_Ch1_{idx}",
            text=text, doc_filename="book.pdf", chunk_index=idx,
        )

    def test_isbn_chunk_is_front_matter(self):
        assert is_front_matter(self._chunk(2, "ISBN 978-7-04-050677-8 定价 58 元"))

    def test_body_chunk_is_not_front_matter(self):
        assert not is_front_matter(self._chunk(33, "用丝绸摩擦过的玻璃棒带正电。"))

    def test_chapter_2_is_never_front_matter(self):
        ch = TextChunk(chunk_id="book.pdf_Ch2_0", text="ISBN 978", chunk_index=0,
                       doc_filename="book.pdf")
        assert not is_front_matter(ch)

    def test_toc_detection(self):
        toc = "第2章 有导体时的静电场 …… 30 2.1 静电场中的导体 31 2.2 电容 35"
        assert looks_like_toc(toc)
        assert not looks_like_toc("1.1 数据库系统概述 数据是数据库中存储的基本对象。")

    def test_classify_drops_prefix_before_last_toc(self):
        chunks = [
            self._chunk(0, "书名页"),
            self._chunk(1, "前言：本书的写作过程"),
            self._chunk(2, "第1章 绪论 …… 1 1.1 概述 2 1.2 数据模型 5 1.3 发展 9"),
            self._chunk(3, "摩擦过的玻璃棒吸引纸屑。"),
            self._chunk(4, "电荷守恒定律成立。"),
        ]
        dropped = classify_front_matter(chunks)
        assert dropped == {chunks[0].chunk_id, chunks[1].chunk_id, chunks[2].chunk_id}

    def test_classify_without_toc_drops_only_keyword_chunks(self):
        chunks = [
            self._chunk(0, "普通高等教育教材"),
            self._chunk(1, "正文第一段，讲电荷。"),
        ]
        assert classify_front_matter(chunks) == set()


# ========================================================================
# Extractor pipeline
# ========================================================================

CHUNKS = [
    TextChunk(chunk_id="doc_Ch1_0", text="机器学习是人工智能的一个分支，通过数据训练模型。",
              doc_filename="doc.txt", chunk_index=0),
    TextChunk(chunk_id="doc_Ch1_1", text="监督学习使用标注数据进行训练，是机器学习的一种方法。",
              doc_filename="doc.txt", chunk_index=1),
    TextChunk(chunk_id="doc_Ch1_2", text="深度学习使用多层神经网络进行特征提取。",
              doc_filename="doc.txt", chunk_index=2),
]

LLM_OUTPUT = {
    "cs": [
        {"n": "机器学习", "d": "AI 分支", "c": "concept", "f": 0,
         "q": "机器学习是人工智能的一个分支"},
        {"n": "监督学习", "d": "用标注数据训练", "c": "method", "f": 1,
         "q": "监督学习使用标注数据进行训练"},
        {"n": "深度学习", "d": "多层神经网络", "c": "method", "f": 2,
         "q": "深度学习使用多层神经网络进行特征提取"},
        # Quote does not exist anywhere → must be dropped
        {"n": "强化学习", "d": "不存在", "c": "method", "f": 0,
         "q": "强化学习通过奖励信号学习策略"},
    ],
    "rs": [
        {"s": "监督学习", "t": "机器学习", "y": "part_of",
         "q": "是机器学习的一种方法"},
        # Type outside the whitelist → dropped
        {"s": "机器学习", "t": "深度学习", "y": "related_to",
         "q": "机器学习是人工智能的一个分支"},
        # Self-loop → dropped
        {"s": "深度学习", "t": "深度学习", "y": "part_of",
         "q": "深度学习使用多层神经网络进行特征提取"},
        # Evidence missing → dropped
        {"s": "监督学习", "t": "深度学习", "y": "part_of",
         "q": "监督学习是深度学习的特例"},
        # Endpoint not defined anywhere → dropped
        {"s": "强化学习", "t": "机器学习", "y": "part_of",
         "q": "机器学习是人工智能的一个分支"},
    ],
}


def _mock_llm_factory(response: dict):
    payload = json.dumps(response, ensure_ascii=False)

    def _make(*_args, **_kwargs):
        async def _ainvoke(*_a, **_k):
            resp = MagicMock()
            resp.content = payload
            return resp

        mock = MagicMock()
        mock.ainvoke = AsyncMock(side_effect=_ainvoke)
        mock.invoke.return_value = MagicMock(content=payload)
        return mock

    return _make


class TestExtractorPipeline:
    def test_evidence_gated_extraction(self, kg):
        from src.agents.extractor import extract_full_document
        from src.config import Configuration

        config = Configuration(llm_model_id="mock", llm_api_key="mock",
                               llm_base_url="http://localhost")

        with patch("src.agents.extractor.ChatOpenAI",
                   side_effect=_mock_llm_factory(LLM_OUTPUT)):
            stats = extract_full_document(CHUNKS, config, kg)

        assert stats["concepts_extracted"] == 3
        assert stats["concepts_dropped_no_evidence"] == 1
        assert stats["relations_extracted"] == 1
        assert stats["relations_dropped_type"] == 1
        assert stats["relations_dropped_self_loop"] == 1
        assert stats["relations_dropped_evidence"] == 1
        assert stats["relations_dropped_endpoint"] == 1
        assert stats["front_matter_skipped"] == 0

        concepts = {c.name: c for c in kg.get_all_concepts()}
        assert set(concepts) == {"机器学习", "监督学习", "深度学习"}
        assert concepts["监督学习"].source_chunk_id == "doc_Ch1_1"

        rels = kg.get_all_relations()
        assert len(rels) == 1
        rel = rels[0]
        assert rel.relation_type == "part_of"
        assert rel.evidence_chunk_id == "doc_Ch1_1"
        assert rel.evidence_quote == "是机器学习的一种方法"
        assert concepts["监督学习"].id == rel.source_id
        assert concepts["机器学习"].id == rel.target_id

    def test_backfill_links_every_mention(self, kg):
        from src.agents.extractor import extract_full_document
        from src.config import Configuration

        config = Configuration(llm_model_id="mock", llm_api_key="mock",
                               llm_base_url="http://localhost")

        with patch("src.agents.extractor.ChatOpenAI",
                   side_effect=_mock_llm_factory(LLM_OUTPUT)):
            extract_full_document(CHUNKS, config, kg)

        ml = kg.get_concept_by_norm(normalize_concept_name("机器学习"))
        linked = {ml.source_chunk_id} | set(filter(None, ml.related_chunk_ids.split(",")))
        # 机器学习 is named in chunk 0 and chunk 1
        assert linked == {"doc_Ch1_0", "doc_Ch1_1"}

    def test_rerun_is_idempotent(self, kg):
        from src.agents.extractor import extract_full_document
        from src.config import Configuration

        config = Configuration(llm_model_id="mock", llm_api_key="mock",
                               llm_base_url="http://localhost")

        with patch("src.agents.extractor.ChatOpenAI",
                   side_effect=_mock_llm_factory(LLM_OUTPUT)):
            extract_full_document(CHUNKS, config, kg)
            before = kg.stats()
            stats2 = extract_full_document(CHUNKS, config, kg)

        after = kg.stats()
        assert after["concepts"] == before["concepts"]
        assert after["relations"] == before["relations"]
        assert stats2["concepts_extracted"] == 0
        assert stats2["concepts_merged_existing"] == 3


# ========================================================================
# Graph invariants
# ========================================================================

class TestGraphInvariants:
    def test_upsert_merges_same_normalized_name(self, kg):
        a = kg.upsert_concept(ConceptNode(id="a", name="关系 模型", description=""))
        assert a.name_norm == "关系模型"
        b = kg.upsert_concept(ConceptNode(
            id="b", name="关系模型（Relational Model）", description="二维表",
            related_chunk_ids="c2",
        ))
        assert b.id == "a"
        assert len(kg.get_all_concepts()) == 1
        assert b.description == "二维表"

    def test_relation_evidence_roundtrip(self, kg):
        kg.add_concept(ConceptNode(id="a", name="A", description=""))
        kg.add_concept(ConceptNode(id="b", name="B", description=""))
        kg.add_relation(RelationEdge(
            id="r1", source_id="a", target_id="b", relation_type="part_of",
            evidence_chunk_id="doc_Ch1_0", evidence_quote="A 是 B 的一部分",
        ))
        rel = kg.get_all_relations()[0]
        assert rel.evidence_chunk_id == "doc_Ch1_0"
        assert rel.evidence_quote == "A 是 B 的一部分"

    def test_neighbors_keep_direction(self, kg):
        kg.add_concept(ConceptNode(id="a", name="A", description=""))
        kg.add_concept(ConceptNode(id="b", name="B", description=""))
        kg.add_relation(RelationEdge(id="r1", source_id="a", target_id="b",
                                     relation_type="prerequisite_of"))

        out = kg.get_neighbors("a")
        inn = kg.get_neighbors("b")
        assert out[0]["direction"] == "out" and out[0]["concept_name"] == "B"
        assert inn[0]["direction"] == "in" and inn[0]["concept_name"] == "A"
        # Legacy keys must survive — rag_search reads them
        for key in ("relation_type", "relation_desc", "concept_id", "description", "category"):
            assert key in out[0]

    def test_duplicate_edges_collapse_and_self_loops_go(self, kg):
        kg.add_concept(ConceptNode(id="a", name="A", description=""))
        kg.add_concept(ConceptNode(id="b", name="B", description=""))
        # The unique index makes the second write replace the first
        kg.add_relation(RelationEdge(id="r1", source_id="a", target_id="b",
                                     relation_type="part_of"))
        kg.add_relation(RelationEdge(id="r2", source_id="a", target_id="b",
                                     relation_type="part_of"))
        kg.add_relation(RelationEdge(id="r3", source_id="a", target_id="a",
                                     relation_type="part_of"))

        assert len(kg.get_all_relations()) == 2
        assert kg.delete_self_loops() == 1
        assert kg.dedupe_relations() == 0
        assert len(kg.get_all_relations()) == 1

    def test_whitelist_has_five_types(self):
        assert set(RELATION_TYPES) == {
            "prerequisite_of", "part_of", "instance_of", "used_in", "defined_by",
        }


# ========================================================================
# pairing
# ========================================================================

class TestPairing:
    def _concept(self, cid, name, chunk_index):
        return ConceptNode(
            id=cid, name=name, description="",
            source_chunk_id=f"d_Ch1_{chunk_index}", doc_filename="d",
        )

    def test_candidate_pairs_skip_near_and_unrelated(self):
        from src.knowledge.pairing import build_candidate_pairs

        concepts = [
            self._concept("c0", "甲", 0),
            self._concept("c1", "乙", 40),
            self._concept("c2", "丙", 80),
            self._concept("c3", "丁", 81),
            self._concept("c4", "戊", 120),
        ]
        vectors = {
            "c0": [1.0, 0.0, 0.0], "c1": [1.0, 0.0, 0.0],
            "c2": [0.0, 1.0, 0.0], "c3": [0.0, 1.0, 0.0],
            "c4": [0.0, 0.0, 1.0],
        }
        names = {c.id: c.name for c in concepts}

        def embed(texts):
            out = []
            for t in texts:
                name = t.split(":")[0]
                cid = next(i for i, n in names.items() if n == name)
                out.append(vectors[cid])
            return out

        pairs = build_candidate_pairs(concepts, embed, top_k=5, min_sim=0.8)
        ids = {frozenset((a.id, b.id)) for a, b, _ in pairs}
        assert frozenset(("c0", "c1")) in ids      # similar and far apart
        assert frozenset(("c2", "c3")) not in ids  # similar but in one window

    def test_judge_accepts_grounded_edge_and_drops_fabricated(self):
        from src.knowledge.pairing import judge_pairs_with_llm

        a = ConceptNode(id="a", name="视图", description="",
                        source_chunk_id="d_Ch1_0", doc_filename="d")
        b = ConceptNode(id="b", name="外模式", description="",
                        source_chunk_id="d_Ch1_40", doc_filename="d")
        b2 = ConceptNode(id="b2", name="模式", description="",
                         source_chunk_id="d_Ch1_80", doc_filename="d")
        chunks = {
            "d_Ch1_0": "视图是从一个或几个基本表导出的表。",
            "d_Ch1_40": "外模式包括若干视图和部分基本表。",
            "d_Ch1_80": "模式是数据库中全体数据的逻辑结构。",
        }
        response = json.dumps({"rs": [
            {"i": 1, "y": "part_of", "q": "外模式包括若干视图和部分基本表", "d": "包含"},
            {"i": 2, "y": "related_to", "q": "视图是从一个或几个基本表导出的表", "d": "非法类型"},
        ]}, ensure_ascii=False)

        llm = MagicMock()
        llm.invoke.return_value = MagicMock(content=response)

        edges, stats = judge_pairs_with_llm([(a, b, 0.9), (a, b2, 0.9)], llm, chunks)
        assert stats["accepted"] == 1
        assert stats["dropped_type"] == 1
        assert edges[0].relation_type == "part_of"
        assert edges[0].evidence_chunk_id == "d_Ch1_40"
        assert edges[0].evidence_quote == "外模式包括若干视图和部分基本表"

    def test_judge_drops_quote_not_in_corpus(self):
        from src.knowledge.pairing import judge_pairs_with_llm

        a = ConceptNode(id="a", name="甲", description="", source_chunk_id="d_Ch1_0",
                        doc_filename="d")
        b = ConceptNode(id="b", name="乙", description="", source_chunk_id="d_Ch1_40",
                        doc_filename="d")
        llm = MagicMock()
        llm.invoke.return_value = MagicMock(content=json.dumps({"rs": [
            {"i": 1, "y": "part_of", "q": "这句话原文里绝对不存在啊", "d": "编的"},
        ]}, ensure_ascii=False))

        edges, stats = judge_pairs_with_llm(
            [(a, b, 0.9)], llm, {"d_Ch1_0": "甲的内容", "d_Ch1_40": "乙的内容"},
        )
        assert edges == []
        assert stats["dropped_evidence"] == 1
