# Unit tests for knowledge extractor pure utility functions

from __future__ import annotations

import json
from unittest.mock import MagicMock

import pytest

from src.agents.extractor import (
    _build_window_batches,
    _parse_json_response,
    _build_batch_input,
)


# ── Helpers ────────────────────────────────────────────────────────────

def _make_chunk(chunk_index=0, doc_filename="test.pdf",
                chapter_title=None, text="sample text", chunk_id=None):
    """Create a mock TextChunk."""
    chunk = MagicMock()
    chunk.chunk_index = chunk_index
    chunk.doc_filename = doc_filename
    chunk.chapter_title = chapter_title
    chunk.text = text
    chunk.chunk_id = chunk_id or f"{doc_filename}_Ch1_{chunk_index}"
    return chunk


# ========================================================================
# _build_window_batches
# ========================================================================

class TestBuildWindowBatches:
    def test_empty_chunks_returns_empty(self):
        assert _build_window_batches([]) == []

    def test_single_chunk_single_batch(self):
        batches = _build_window_batches([_make_chunk(0)], window_size=3)
        assert len(batches) == 1
        assert len(batches[0]) == 1

    def test_short_document_is_one_window(self):
        chunks = [_make_chunk(i) for i in range(5)]
        batches = _build_window_batches(chunks, window_size=20)
        assert len(batches) == 1
        assert len(batches[0]) == 5

    def test_windows_overlap_and_cover_everything(self):
        chunks = [_make_chunk(i) for i in range(50)]
        batches = _build_window_batches(chunks, window_size=20, stride=12)
        assert len(batches) > 1
        seen = {c.chunk_id for batch in batches for c in batch}
        assert seen == {c.chunk_id for c in chunks}
        # Consecutive windows share window_size - stride chunks
        first = {c.chunk_id for c in batches[0]}
        second = {c.chunk_id for c in batches[1]}
        assert len(first & second) == 8

    def test_windows_never_mix_documents(self):
        chunks = [_make_chunk(i, doc_filename="a.pdf") for i in range(30)]
        chunks += [_make_chunk(i, doc_filename="b.pdf") for i in range(30)]
        batches = _build_window_batches(chunks, window_size=20, stride=12)
        for batch in batches:
            assert len({c.doc_filename for c in batch}) == 1

    def test_unsorted_input_is_sorted_by_position(self):
        chunks = [_make_chunk(i) for i in (5, 0, 3, 1, 4, 2)]
        batches = _build_window_batches(chunks, window_size=2, stride=1)
        ordered = [c.chunk_index for batch in batches for c in batch]
        # Every window should start at a position <= the next window's start
        starts = [batch[0].chunk_index for batch in batches]
        assert starts == sorted(starts)
        assert min(ordered) == 0 and max(ordered) == 5


# ========================================================================
# _parse_json_response
# ========================================================================

class TestParseJsonResponse:
    def test_parse_valid_json(self):
        data = _parse_json_response('{"key": "value"}')
        assert data == {"key": "value"}

    def test_parse_json_in_text_with_prefix(self):
        """Should extract JSON even when prefixed with text."""
        data = _parse_json_response('Some text\n{"concepts": [], "relations": []}\nMore text')
        assert data == {"concepts": [], "relations": []}

    def test_parse_json_with_markdown_code_block(self):
        """Should handle JSON inside ```json code blocks."""
        content = '```json\n{"concepts": [{"name": "AI"}]}\n```'
        data = _parse_json_response(content)
        assert data is not None
        assert data["concepts"][0]["name"] == "AI"

    def test_parse_nested_json(self):
        """Should handle nested braces correctly."""
        content = '{"a": {"b": {"c": "deep"}}}'
        data = _parse_json_response(content)
        assert data == {"a": {"b": {"c": "deep"}}}

    def test_parse_malformed_json_returns_none(self):
        assert _parse_json_response("not json at all") is None

    def test_parse_unbalanced_braces_returns_none(self):
        assert _parse_json_response('{"a": "b"') is None

    def test_parse_empty_string_returns_none(self):
        assert _parse_json_response("") is None

    def test_parse_no_braces_returns_none(self):
        assert _parse_json_response("no curly braces here") is None

    def test_parse_multiple_json_objects_takes_first(self):
        """Should parse the first complete JSON object."""
        content = '{"first": 1} extra {"second": 2}'
        data = _parse_json_response(content)
        assert data == {"first": 1}


# ========================================================================
# _build_batch_input
# ========================================================================

class TestBuildBatchInput:
    def test_basic_input_with_chapter(self):
        chunks = [
            _make_chunk(0, doc_filename="book.pdf", chapter_title="第一章",
                       text="这是第一章的内容。"),
        ]
        combined, source_file, source_chapter = _build_batch_input(
            chunks, chunk_max_chars=1000,
        )
        assert source_file == "book.pdf"
        assert source_chapter == "第一章"
        assert "这是第一章的内容" in combined
        assert "[片段 0 | book.pdf | 第一章]" in combined

    def test_basic_input_without_chapter(self):
        chunks = [
            _make_chunk(0, doc_filename="notes.txt", chapter_title=None,
                       text="纯文本内容。"),
        ]
        combined, source_file, source_chapter = _build_batch_input(
            chunks, chunk_max_chars=1000,
        )
        assert source_file == "notes.txt"
        assert source_chapter is None
        assert "[片段 0 | notes.txt]" in combined

    def test_truncates_long_text(self):
        """Text longer than chunk_max_chars should be truncated."""
        long_text = "A" * 500
        chunks = [_make_chunk(0, text=long_text)]
        combined, _, _ = _build_batch_input(chunks, chunk_max_chars=100)
        assert len(combined) < 500

    def test_skips_empty_chunks(self):
        chunks = [
            _make_chunk(0, text="   "),  # whitespace only
            _make_chunk(1, text="valid text"),
        ]
        combined, _, _ = _build_batch_input(chunks, chunk_max_chars=1000)
        assert "valid text" in combined

    def test_multiple_chunks_separated(self):
        chunks = [
            _make_chunk(0, text="chunk1"),
            _make_chunk(1, text="chunk2"),
        ]
        combined, _, _ = _build_batch_input(chunks, chunk_max_chars=1000)
        assert "---" in combined  # Separator between chunks
        assert "chunk1" in combined
        assert "chunk2" in combined

    def test_all_empty_chunks_produces_empty_string(self):
        chunks = [
            _make_chunk(0, text="   "),
            _make_chunk(1, text=""),
        ]
        combined, _, _ = _build_batch_input(chunks, chunk_max_chars=1000)
        assert combined == ""
