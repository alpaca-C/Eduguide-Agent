"""Routing tests for book-level structure questions.

These phrasings used to bypass both routers ("NLP 有哪些大章" has no
"第X章" token), so the question fell back to plain rag_search and the model
only ever saw the top-k paragraphs of the highest-ranked chapter.
"""

import pytest

from src.tools.chapter_overview import looks_like_chapter_question, _pick_docs, _shares_term
from src.tools.rag_search import _STRUCTURE_QUERY_RE


class _TwoDocVS:
    def get_doc_names(self, owner_id=""):
        return ["NLP知识体系(1).docx", "数据库系统概论（第5版）.pdf"]


def test_pick_docs_narrows_by_book_name(monkeypatch):
    import src.tools.chapter_overview as co
    monkeypatch.setattr(co, "_vector_store", _TwoDocVS())

    assert _pick_docs("NLP有哪些大章", None) == ["NLP知识体系(1).docx"]
    assert _pick_docs("数据库有哪些大章", None) == ["数据库系统概论（第5版）.pdf"]


def test_pick_docs_keeps_all_when_unnamed(monkeypatch):
    import src.tools.chapter_overview as co
    monkeypatch.setattr(co, "_vector_store", _TwoDocVS())

    assert len(_pick_docs("这本书有哪些大章", None)) == 2


def test_shares_term_ignores_short_generic_runs():
    assert _shares_term("NLP知识体系(1).docx", "nlp有哪些大章") is True
    assert _shares_term("数据库系统概论（第5版）.pdf", "nlp有哪些大章") is False


@pytest.mark.parametrize("query", [
    "NLP包含哪些大点",
    "NLP包括哪些大点",
    "NLP有哪些大章",
    "NLP分为哪些大章",
    "NLP分为哪几章",
    "NLP有哪几个模块",
    "NLP的主要大点",
    "NLP知识体系",
    "这本书每章讲什么",
    "第八章讲了什么",
    "这一章的主要内容",
])
def test_book_level_questions_route_to_chapter_overview(query):
    assert looks_like_chapter_question(query) is True


@pytest.mark.parametrize("query", [
    "什么是自注意力机制",
    "NLP有哪些应用",
    "BERT和GPT的区别",
    "你好",
    "解释一下8.3节的语言模型",
])
def test_concept_questions_stay_on_rag_search(query):
    # "解释一下8.3节的语言模型" is a concept question about one section; the
    # chapter tool would summarize the whole section instead of answering it.
    assert looks_like_chapter_question(query) is False


@pytest.mark.parametrize("query", [
    "NLP包含哪些大点",
    "NLP有哪些大章",
    "NLP分为哪些大章",
    "NLP的主要大点",
    "NLP知识体系",
    "这本书包含哪些大点",
])
def test_structure_regex_covers_common_phrasings(query):
    assert _STRUCTURE_QUERY_RE.search(query) is not None


@pytest.mark.parametrize("query", [
    "什么是自注意力机制",
    "NLP有哪些应用",
    "BERT和GPT的区别",
])
def test_structure_regex_ignores_concept_questions(query):
    assert _STRUCTURE_QUERY_RE.search(query) is None
