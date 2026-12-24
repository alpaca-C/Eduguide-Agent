"""Structural questions must see the chapter outline, not just top-k chunks.

"What does this book cover" cannot be answered by the five most similar
paragraphs: the answer is the chapter list, which lives in chunk metadata.
"""

from __future__ import annotations

import pytest

from src.tools import rag_search as rs


class _FakeVS:
    def __init__(self, docs: dict[str, list[str]]):
        self._docs = docs

    def get_doc_names(self, owner_id=""):
        return sorted(self._docs)

    def get_document_outline(self, name, owner_id=""):
        return list(self._docs.get(name, []))

    def _search_dense(self, query, top_k, filter_docs=None, owner_id=""):
        return []


@pytest.fixture
def fake_store(monkeypatch):
    vs = _FakeVS({
        "nlp.docx": [
            "8.1 LA 词法分析(Lexical Analysis)",
            "8.2 LA 词汇语义分析(Lexical Semantic Analysis)",
            "8.3 LM 语言模型(Language Model)",
        ],
    })
    monkeypatch.setattr(rs, "_vector_store", vs)
    monkeypatch.setattr(rs, "_knowledge_graph", None)
    return vs


def test_structure_query_without_chunks_returns_outline(fake_store):
    result = rs._candidates_to_result("NLP包含哪些大点", top_k=5, filter_docs=None, full=False)

    assert "文档结构" in result.content
    assert "8.1 LA 词法分析" in result.content
    assert "8.3 LM 语言模型" in result.content
    assert result.metadata["outline_injected"] is True
    # Outline order follows the document, not insertion into a set.
    assert result.content.index("8.1 ") < result.content.index("8.3 ")


def test_non_structure_query_still_reports_empty(fake_store):
    result = rs._candidates_to_result("什么是自注意力机制", top_k=5, filter_docs=None, full=False)

    assert "未找到相关内容" in result.content
    assert result.metadata.get("outline_injected") is not True


def test_outline_follows_retrieved_document_when_unfiltered(monkeypatch):
    class _HitVS(_FakeVS):
        def _search_dense(self, query, top_k, filter_docs=None, owner_id=""):
            return [{
                "chunk_id": "nlp.docx_Ch8001_0",
                "text": "自然语言处理知识体系包含14个一级知识单元。",
                "doc_filename": "nlp.docx",
                "chapter_title": "8.1 LA 词法分析(Lexical Analysis)",
            }]

    vs = _HitVS({
        "nlp.docx": ["8.1 LA 词法分析"],
        "db.pdf": ["第一章 绪论"],
    })
    monkeypatch.setattr(rs, "_vector_store", vs)
    monkeypatch.setattr(rs, "_knowledge_graph", None)

    result = rs._candidates_to_result("NLP包含哪些大点", top_k=5, filter_docs=None, full=False)

    assert "nlp.docx" in result.content
    assert "db.pdf" not in result.content


def test_outline_respects_doc_filter(fake_store, monkeypatch):
    fake_store._docs["db.pdf"] = ["第一章 绪论", "第二章 关系数据库"]
    result = rs._candidates_to_result(
        "这本书有哪些章节", top_k=5, filter_docs={"db.pdf"}, full=False,
    )

    assert "db.pdf" in result.content
    assert "nlp.docx" not in result.content


def test_whole_document_import_has_no_outline(fake_store, monkeypatch):
    monkeypatch.setattr(rs, "_vector_store", _FakeVS({"notes.txt": ["全文"]}))
    result = rs._candidates_to_result("这个文档包含哪些内容", top_k=5, filter_docs=None, full=False)

    assert "文档结构" not in result.content
