"""Concept -> chapter mapping and its cleanup paths."""

from __future__ import annotations

import pytest

from src.knowledge.chapter_concepts import (
    build_concept_chapter_rows,
    ensure_doc_concept_chapters,
    rebuild_doc_concept_chapters,
)
from src.knowledge.graph import ConceptNode, KnowledgeGraph, RelationEdge

DOC = "book.pdf"


class _FakeVS:
    def __init__(self):
        self.grouped = {
            "第1章": [
                {"chunk_id": "book.pdf_Ch1_0", "chapter_title": "第1章"},
                {"chunk_id": "book.pdf_Ch1_1", "chapter_title": "第1章"},
            ],
            "第2章": [
                {"chunk_id": "book.pdf_Ch2_0", "chapter_title": "第2章"},
                {"chunk_id": "book.pdf_Ch2_1", "chapter_title": "第2章"},
            ],
        }

    def get_chunks_by_chapter(self, filename, owner_id=""):
        return self.grouped

    def get_document_outline(self, filename, owner_id=""):
        return list(self.grouped)


def _concept(concept_id, name, source="", related=""):
    return ConceptNode(
        id=concept_id,
        name=name,
        description=f"{name} 的说明",
        source_chunk_id=source,
        related_chunk_ids=related,
        doc_filename=DOC,
    )


@pytest.fixture
def kg(tmp_path):
    return KnowledgeGraph(str(tmp_path / "kg.db"))


def _rows(kg, vs=None):
    return build_concept_chapter_rows(kg, vs or _FakeVS(), DOC)


def test_primary_and_mention_chapters_are_separate(kg):
    kg.add_concept(_concept(
        "c1", "概念一",
        source="book.pdf_Ch1_0",
        related="book.pdf_Ch1_0,book.pdf_Ch2_0",
    ))

    rows = _rows(kg)

    assert [(r["chapter_title"], r["role"]) for r in rows] == [
        ("第1章", "primary"),
        ("第2章", "mention"),
    ]
    by_chapter = {r["chapter_title"]: r for r in rows}
    assert by_chapter["第1章"]["chunk_ids"] == "book.pdf_Ch1_0"
    assert by_chapter["第2章"]["chunk_ids"] == "book.pdf_Ch2_0"


def test_versioned_source_id_matches_current_chunk(kg):
    kg.add_concept(_concept(
        "c1", "概念一", source="book.pdf_Ch1_0_v2",
    ))

    rows = _rows(kg)

    assert len(rows) == 1
    assert rows[0]["role"] == "primary"
    assert rows[0]["chapter_title"] == "第1章"


def test_stale_source_falls_back_to_first_related_chapter(kg):
    kg.add_concept(_concept(
        "c1", "概念一", source="book.pdf_Ch9_0", related="book.pdf_Ch2_1",
    ))

    rows = _rows(kg)

    assert len(rows) == 1
    assert rows[0]["chapter_title"] == "第2章"
    assert rows[0]["role"] == "primary"


def test_concept_owned_by_another_doc_is_mapped_as_mention(kg):
    kg.add_concept(ConceptNode(
        id="c1",
        name="跨文档概念",
        description="首次定义在另一本书。",
        source_chunk_id="other.pdf_Ch1_0",
        related_chunk_ids="other.pdf_Ch1_0,book.pdf_Ch2_0",
        doc_filename="other.pdf",
    ))

    rows = _rows(kg)

    assert len(rows) == 1
    assert rows[0]["chapter_title"] == "第2章"
    assert rows[0]["role"] == "mention"


def test_graph_placeholder_and_unmapped_concepts_are_skipped(kg):
    kg.add_concept(_concept("c1", "占位概念", source="kg:node-1"))
    kg.add_concept(_concept("c2", "未映射概念", source="book.pdf_Ch9_0"))

    assert _rows(kg) == []


def test_empty_chapter_titles_are_ignored(kg):
    vs = _FakeVS()
    vs.grouped[""] = [{"chunk_id": "book.pdf_nochapter_0"}]
    kg.add_concept(_concept("c1", "概念一", source="book.pdf_nochapter_0"))

    assert _rows(kg, vs) == []


def test_replace_and_filter_by_chapter(kg):
    kg.add_concept(_concept(
        "c1", "概念一",
        source="book.pdf_Ch1_0",
        related="book.pdf_Ch1_0,book.pdf_Ch2_0",
    ))
    kg.add_concept(_concept("c2", "概念二", source="book.pdf_Ch2_1"))

    written = rebuild_doc_concept_chapters(kg, _FakeVS(), DOC)

    assert written == 3
    assert len(kg.get_concept_chapters(DOC)) == 3
    chapter1 = kg.get_concept_chapters(DOC, "第1章")
    assert [row["concept_id"] for row in chapter1] == ["c1"]
    assert chapter1[0]["name"] == "概念一"
    assert chapter1[0]["role"] == "primary"


def test_ensure_refreshes_mapping(kg):
    kg.add_concept(_concept("c1", "概念一", source="book.pdf_Ch1_0"))

    first = ensure_doc_concept_chapters(kg, _FakeVS(), DOC)
    second = ensure_doc_concept_chapters(kg, _FakeVS(), DOC)

    assert len(first) == 1
    assert second == first


def test_remove_by_doc_clears_mapping(kg):
    kg.add_concept(_concept("c1", "概念一", source="book.pdf_Ch1_0"))
    rebuild_doc_concept_chapters(kg, _FakeVS(), DOC)

    assert kg.remove_by_doc(DOC) == 1

    assert kg.get_concept_chapters(DOC) == []
    assert kg.stats()["concept_chapters"] == 0


def test_remove_by_chapter_clears_its_rows_and_deleted_concepts(kg):
    kg.add_concept(_concept(
        "c1", "概念一",
        source="book.pdf_Ch1_0",
        related="book.pdf_Ch1_0,book.pdf_Ch2_0",
    ))
    kg.add_concept(_concept("c2", "概念二", source="book.pdf_Ch2_1"))
    rebuild_doc_concept_chapters(kg, _FakeVS(), DOC)

    removed = kg.remove_by_chapter(DOC, "第1章")

    assert removed == 1
    rows = kg.get_concept_chapters(DOC)
    assert [(r["chapter_title"], r["concept_id"]) for r in rows] == [
        ("第2章", "c2"),
    ]


def test_clear_removes_mapping(kg):
    kg.add_concept(_concept("c1", "概念一", source="book.pdf_Ch1_0"))
    rebuild_doc_concept_chapters(kg, _FakeVS(), DOC)

    kg.clear()

    assert kg.get_concept_chapters(DOC) == []


def test_position_reflects_chunk_order_inside_chapter(kg):
    kg.add_concept(_concept("c1", "后出现的概念", source="book.pdf_Ch1_1"))

    rows = _rows(kg)

    assert len(rows) == 1
    assert rows[0]["position"] == 1


def test_relation_degree_counts_both_directions(kg):
    kg.add_concept(_concept("c1", "概念一", source="book.pdf_Ch1_0"))
    kg.add_concept(_concept("c2", "概念二", source="book.pdf_Ch1_1"))
    kg.add_concept(_concept("c3", "概念三", source="book.pdf_Ch2_0"))
    for i, (source, target) in enumerate((("c1", "c2"), ("c2", "c3"))):
        kg.add_relation(RelationEdge(
            id=f"r{i}",
            source_id=source,
            target_id=target,
            relation_type="related_to",
        ))

    assert kg.get_concept_degrees(["c1", "c2", "c3", "missing"]) == {
        "c1": 1,
        "c2": 2,
        "c3": 1,
    }
