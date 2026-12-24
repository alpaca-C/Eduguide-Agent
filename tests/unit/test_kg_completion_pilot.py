"""Pure tests for the KG pilot. No model, network or textbook needed."""

import pytest

from scripts import pilot_kg_completion as p


def test_stratified_sample_is_order_independent():
    questions = []
    for ch in range(1, 7):
        for i in range(16):
            questions.append(
                dict(question_id=f"{ch}_{i}", relevant_chunks=[f"book_Ch{ch}_{j}" for j in range(1 + i % 2)])
            )
    chosen = p.sample(questions)
    assert chosen == p.sample(list(reversed(questions)))
    assert len(chosen) == 24
    assert sum(len(q["relevant_chunks"]) > 1 for q in chosen) == 14
    assert {p.chapter(q["relevant_chunks"][0]) for q in chosen} == set(range(1, 7))


def test_verifier_requires_supplied_excerpt_and_original_document():
    quote = "数据的完整性指数据的正确性"
    result = {"k": 0, "q": quote}
    assert p.validate_support(result, [("id", quote)], {"id": quote})["evidence_chunk_id"] == "id"
    assert p.validate_support(result, [("id", "另一段")], {"id": quote}) is None
    assert p.validate_support(result, [("id", quote)], {"id": "另一段"}) is None
    assert p.validate_support({"k": -1, "q": quote}, [("id", quote)], {"id": quote}) is None


def test_unverified_duplicates_existing_pairs_and_self_edges_excluded(monkeypatch):
    nodes = [{"id": s} for s in "abc"]
    suggestions = [{"s": s, "t": t, "y": "part_of"} for s, t in [(1, 0), (2, 2), (1, 2), (2, 1), (0, 5)]]
    monkeypatch.setattr(p, "infer", lambda *args: suggestions)
    extra = p.inferred(nodes, [{"source_id": "a", "target_id": "b"}])
    assert extra == [{"source_id": "b", "target_id": "c", "relation_type": "part_of"}]


def test_offline_cannot_call_model(tmp_path, monkeypatch):
    monkeypatch.setattr(p, "OUT", tmp_path)
    with pytest.raises(RuntimeError, match="Missing cached"):
        p.request("test", "example")
    assert not list(tmp_path.iterdir())
