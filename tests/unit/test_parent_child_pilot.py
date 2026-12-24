"""Tests for the offline parent/child retrieval pilot."""

from types import SimpleNamespace

from scripts import pilot_parent_child as pilot
from src.documents.chunker import TextChunk


def test_splitting_preserves_parent_identity_and_character_coverage():
    text = "这是测试段落。" * 150
    p = TextChunk(chunk_id="book_Ch2_1", text=text, doc_filename="book", chunk_index=1)
    children = pilot.split([p])
    assert len(children) > 1
    covered = set()
    for child in children:
        m = child.metadata
        assert m["parent"] == p.chunk_id
        assert m["siblings"] == len(children)
        assert text[m["start"] : m["end"]] == child.text
        assert len(child.text) <= 250
        covered.update(range(m["start"], m["end"]))
    assert len(covered) == len(text)


def sample_children():
    return {
        f"{p}#c{i}": SimpleNamespace(metadata={"parent": p, "siblings": n})
        for p, n in [("x", 4), ("y", 3), ("z", 1)]
        for i in range(n)
    }


def test_parent_returns_best_child_position_and_deduplicates():
    ids = ["x#c3", "y#c0", "x#c1", "z#c0", "y#c1"]
    c = sample_children()
    assert pilot.returns("C", ids, c) == ["x", "y", "z"]
    assert pilot.returns("B", ids, c) == ids


def test_dynamic_merge_requires_strict_majority_and_two_hits():
    ids = ["x#c3", "y#c0", "x#c1", "z#c0", "y#c1"]
    assert pilot.returns("D", ids, sample_children()) == ["x#c3", "y", "x#c1", "z#c0"]


def test_context_preserves_full_units_within_budget(monkeypatch):
    monkeypatch.setattr(pilot, "BUDGET", 14)
    used, text = pilot.pack(["a", "b", "c"], {"a": "aa", "b": "bbbbbb", "c": "cc"}, len)
    assert used == ["a", "c"]
    assert text == "[1] aa\n\n[2] cc"


def test_question_is_part_of_response_cache_key():
    assert pilot.digest(pilot.messages("甲", "教科书")) != pilot.digest(pilot.messages("乙", "教科书"))
