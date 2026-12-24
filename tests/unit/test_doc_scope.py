"""Unit tests for document scope resolution.

The resolver is pure: it maps names suggested by the UI, the Router, or the
question onto filenames that actually exist in the catalog.  No Chroma, no
LLM, no tool registry.
"""

from __future__ import annotations

import pytest

from src.tools.doc_scope import (
    DocScope,
    build_doc_catalog,
    doc_clarification_candidates,
    doc_stem,
    find_docs_in_question,
    format_doc_catalog,
    match_doc_names,
    normalize_doc_name,
    resolve_book_filter,
    resolve_doc_scope,
)

CATALOG = [
    "电磁学.pdf",
    "数据库系统概论.pdf",
    "人工智能导论.docx",
]


class TestNameHelpers:
    def test_doc_stem_strips_extension_and_directory(self):
        assert doc_stem("D:/books/电磁学.pdf") == "电磁学"
        assert doc_stem("README") == "README"

    def test_normalize_is_case_and_space_insensitive(self):
        assert normalize_doc_name("  AI 导论.PDF ") == "ai导论.pdf"


class TestMatchDocNames:
    def test_exact_filename(self):
        assert match_doc_names(["电磁学.pdf"], CATALOG) == ["电磁学.pdf"]

    def test_exact_stem(self):
        assert match_doc_names(["电磁学"], CATALOG) == ["电磁学.pdf"]

    def test_alias_with_suffix(self):
        assert match_doc_names(["电磁学教材"], CATALOG) == ["电磁学.pdf"]

    def test_multiple_names_preserve_catalog_order(self):
        assert match_doc_names(
            ["数据库系统概论", "电磁学"], CATALOG,
        ) == ["电磁学.pdf", "数据库系统概论.pdf"]

    def test_unknown_name_is_dropped(self):
        assert match_doc_names(["量子力学"], CATALOG) == []

    def test_no_catalog_returns_empty(self):
        assert match_doc_names(["电磁学"], []) == []

    def test_one_character_does_not_fuzzily_match(self):
        assert match_doc_names(["电"], CATALOG) == []


class TestFindDocsInQuestion:
    def test_stem_appears_in_question(self):
        assert find_docs_in_question("电磁学里高斯定理怎么推", CATALOG) == ["电磁学.pdf"]

    def test_multiple_books_mentioned(self):
        assert find_docs_in_question(
            "比较电磁学和数据库系统概论的索引设计", CATALOG,
        ) == ["电磁学.pdf", "数据库系统概论.pdf"]

    def test_no_book_mentioned(self):
        assert find_docs_in_question("什么是电场", CATALOG) == []


class TestResolveDocScope:
    def test_explicit_selection_wins(self):
        scope = resolve_doc_scope(
            "比较电磁学和数据库系统概论", {"电磁学.pdf"}, ["数据库系统概论.pdf"], CATALOG,
        )
        assert scope == DocScope({"电磁学.pdf"}, "explicit")

    def test_router_target_docs(self):
        scope = resolve_doc_scope(
            "比较两本书的索引设计", None, ["电磁学教材", "数据库系统概论"], CATALOG,
        )
        assert scope.docs == {"电磁学.pdf", "数据库系统概论.pdf"}
        assert scope.source == "router"

    def test_invalid_router_target_falls_back_to_question(self):
        scope = resolve_doc_scope(
            "电磁学里高斯定理怎么推", None, ["量子力学"], CATALOG,
        )
        assert scope.docs == {"电磁学.pdf"}
        assert scope.source == "question"
        assert scope.rejected == ("量子力学",)

    def test_no_signal_means_all_books(self):
        scope = resolve_doc_scope("什么是电场", None, [], CATALOG)
        assert scope.docs is None
        assert scope.source == "all"

    def test_empty_catalog_never_invents_a_filter(self):
        scope = resolve_doc_scope("电磁学是什么", None, ["电磁学.pdf"], [])
        assert scope.docs is None
        assert scope.source == "all"


class TestResolveBookFilter:
    def test_no_books_keeps_existing_filter(self):
        scope, rejected = resolve_book_filter(None, {"电磁学.pdf"}, CATALOG)
        assert scope == {"电磁学.pdf"}
        assert rejected == ()

    def test_books_map_to_filenames(self):
        scope, rejected = resolve_book_filter(["电磁学"], None, CATALOG)
        assert scope == {"电磁学.pdf"}
        assert rejected == ()

    def test_unknown_books_do_not_create_a_filter(self):
        scope, rejected = resolve_book_filter(["量子力学"], None, CATALOG)
        assert scope is None
        assert rejected == ("量子力学",)

    def test_partially_unknown_books_report_only_the_unknown(self):
        scope, rejected = resolve_book_filter(
            ["电磁学", "量子力学"], None, CATALOG,
        )
        assert scope == {"电磁学.pdf"}
        assert rejected == ("量子力学",)

    def test_books_narrow_an_existing_filter(self):
        scope, rejected = resolve_book_filter(
            ["电磁学", "数据库系统概论"], {"电磁学.pdf"}, CATALOG,
        )
        assert scope == {"电磁学.pdf"}
        assert rejected == ("数据库系统概论",)

    def test_books_cannot_widen_an_explicit_filter(self):
        scope, rejected = resolve_book_filter(
            ["数据库系统概论"], {"电磁学.pdf"}, CATALOG,
        )
        assert scope == {"电磁学.pdf"}
        assert rejected == ("数据库系统概论",)


class TestFormatDocCatalog:
    def test_empty_catalog(self):
        assert format_doc_catalog([]) == "（暂无已索引教材）"

    def test_lists_names(self):
        text = format_doc_catalog(CATALOG)
        assert "电磁学.pdf" in text
        assert "数据库系统概论.pdf" in text

    def test_caps_long_catalogs(self):
        catalog = [f"book{i}.pdf" for i in range(60)]
        text = format_doc_catalog(catalog, max_docs=5)
        assert text.count("- book") == 5
        assert "另有 55 本未列出" in text


class TestBuildDocCatalog:
    def test_uses_vector_store_names(self, monkeypatch):
        import src.tools.rag_search as rag_search

        monkeypatch.setattr(
            rag_search, "get_doc_names",
            lambda owner_id="": ["b.pdf", "a.pdf", "a.pdf"],
        )
        assert build_doc_catalog() == ["a.pdf", "b.pdf"]

    def test_failure_returns_empty(self, monkeypatch):
        import src.tools.rag_search as rag_search

        def boom(owner_id=""):
            raise RuntimeError("not initialized")

        monkeypatch.setattr(rag_search, "get_doc_names", boom)
        assert build_doc_catalog() == []


@pytest.mark.parametrize("value", [None, "", "  "])
def test_empty_values_are_ignored(value):
    assert match_doc_names([value], CATALOG) == []


class TestDocClarification:
    def test_referential_phrase_without_names_asks(self):
        candidates = doc_clarification_candidates(
            "比较一下这两本书里的索引设计", None, CATALOG,
        )
        assert candidates == CATALOG

    def test_explicit_selection_needs_no_question(self):
        assert doc_clarification_candidates(
            "这两本书有什么区别", {"电磁学.pdf"}, CATALOG,
        ) == []

    def test_single_book_catalog_needs_no_question(self):
        assert doc_clarification_candidates(
            "这两本书有什么区别", None, ["电磁学.pdf"],
        ) == []

    def test_named_books_are_resolved_without_asking(self):
        assert doc_clarification_candidates(
            "比较电磁学和数据库系统概论的索引", None, CATALOG,
        ) == []

    def test_ordinary_question_is_untouched(self):
        assert doc_clarification_candidates(
            "什么是电场", None, CATALOG,
        ) == []

    def test_candidate_list_is_capped(self):
        catalog = [f"book{i}.pdf" for i in range(30)]
        candidates = doc_clarification_candidates(
            "这几本书都讲了什么", None, catalog,
        )
        assert len(candidates) == 12
