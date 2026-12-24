# Unit tests for turning graph concepts into chunk candidates.

from __future__ import annotations

import tempfile
from pathlib import Path

import pytest

from src.knowledge.graph import ConceptNode, KnowledgeGraph, RelationEdge
from src.knowledge.retrieval import retrieve_graph_chunks, split_chunk_ids


@pytest.fixture
def kg():
    # ignore_cleanup_errors=True needed for Windows (SQLite file locks)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmpdir:
        db_path = str(Path(tmpdir) / "graph.db")
        graph = KnowledgeGraph(db_path=db_path)
        graph.add_concept(ConceptNode(
            id="A", name="数据库", description="存储数据的系统",
            source_chunk_id="cA", related_chunk_ids="cA2,cA3",
        ))
        graph.add_concept(ConceptNode(
            id="B", name="索引", description="加速查询的结构",
            source_chunk_id="cB",
        ))
        graph.add_concept(ConceptNode(
            id="C", name="B+树", description="一种索引结构",
            source_chunk_id="cC",
        ))
        graph.add_relation(RelationEdge(
            id="r1", source_id="A", target_id="B",
            relation_type="prerequisite_of", evidence_chunk_id="cE1",
            evidence_quote="数据库依赖索引加速",
        ))
        graph.add_relation(RelationEdge(
            id="r2", source_id="B", target_id="C",
            relation_type="instance_of", evidence_chunk_id="cE2",
            evidence_quote="B+树是一种索引",
        ))
        yield graph


def _seed(concept_id="A", name="数据库", sim=0.8):
    # Mirrors concept A in the fixture: a source chunk plus two mentions.
    return ConceptNode(
        id=concept_id, name=name, description="",
        source_chunk_id="cA", related_chunk_ids="cA2,cA3",
        metadata={"kg_sim": sim},
    )


def test_split_chunk_ids_dedupes_and_preserves_order():
    assert split_chunk_ids("a, b,,a , c") == ["a", "b", "c"]
    assert split_chunk_ids("") == []
    assert split_chunk_ids(None) == []


def test_empty_inputs_return_empty(kg):
    assert retrieve_graph_chunks([], kg) == []
    assert retrieve_graph_chunks([_seed()], None) == []
    assert retrieve_graph_chunks([_seed()], kg, hops=0) == []


def test_seed_source_and_related_weights(kg):
    hits = {h.chunk_id: h for h in retrieve_graph_chunks([_seed()], kg, hops=1)}
    assert hits["cA"].score == pytest.approx(0.8)
    assert hits["cA2"].score == pytest.approx(0.4)
    assert hits["cA3"].score == pytest.approx(0.4)
    assert hits["cA2"].via == "related"


def test_evidence_chunk_is_eight_tenths_of_its_hop(kg):
    hits = {h.chunk_id: h for h in retrieve_graph_chunks([_seed()], kg, hops=1)}
    # hop-1 neighbour source chunk: 0.8 * decay(0.6) = 0.48
    assert hits["cB"].score == pytest.approx(0.48)
    # the same hop's evidence chunk: 0.48 * 0.8
    assert hits["cE1"].score == pytest.approx(0.384)
    assert hits["cE1"].via == "evidence"
    assert hits["cE1"].relation_type == "prerequisite_of"


def test_second_hop_decays_below_first(kg):
    hits = {h.chunk_id: h for h in retrieve_graph_chunks([_seed()], kg, hops=2)}
    assert hits["cC"].score == pytest.approx(0.8 * 0.6 * 0.6)
    assert hits["cE2"].score == pytest.approx(0.8 * 0.6 * 0.6 * 0.8)
    assert hits["cC"].score < hits["cB"].score < hits["cA"].score


def test_without_second_hop_far_chunks_absent(kg):
    hits = {h.chunk_id for h in retrieve_graph_chunks([_seed()], kg, hops=1)}
    assert "cC" not in hits and "cE2" not in hits


def test_max_chunks_truncates(kg):
    hits = retrieve_graph_chunks([_seed()], kg, hops=2, max_chunks=2)
    assert len(hits) == 2
    assert hits[0].chunk_id == "cA"          # still sorted by score


def test_related_per_concept_zero_keeps_evidence_only(kg):
    hits = {h.chunk_id for h in
            retrieve_graph_chunks([_seed()], kg, hops=1, related_per_concept=0)}
    assert "cA2" not in hits and "cA3" not in hits
    assert "cA" in hits and "cE1" in hits


def test_placeholder_chunk_ids_are_skipped(kg):
    seed = ConceptNode(id="A", name="数据库", description="",
                       source_chunk_id="kg:A", metadata={"kg_sim": 0.9})
    hits = retrieve_graph_chunks([seed], kg, hops=1)
    assert all(not h.chunk_id.startswith("kg:") for h in hits)
    assert "cE1" in {h.chunk_id for h in hits}


def test_seed_without_similarity_is_ignored(kg):
    seed = ConceptNode(id="A", name="数据库", description="",
                       source_chunk_id="cA", metadata={})
    assert retrieve_graph_chunks([seed], kg, hops=2) == []


def test_cycles_terminate(kg):
    kg.add_relation(RelationEdge(
        id="r3", source_id="B", target_id="A",
        relation_type="part_of", evidence_chunk_id="cE3",
    ))
    hits = retrieve_graph_chunks([_seed()], kg, hops=4)
    ids = [h.chunk_id for h in hits]
    assert len(ids) == len(set(ids))
    assert {h.chunk_id for h in hits} <= {"cA", "cA2", "cA3", "cB", "cC", "cE1", "cE2", "cE3"}


def test_get_neighbors_batch_returns_both_directions(kg):
    got = kg.get_neighbors_batch(["B"])
    directions = {(e["concept_id"], e["direction"]) for e in got["B"]}
    assert ("A", "in") in directions      # A -> B
    assert ("C", "out") in directions     # B -> C
    edge = next(e for e in got["B"] if e["concept_id"] == "A")
    assert edge["evidence_chunk_id"] == "cE1"
    assert edge["source_chunk_id"] == "cA"
    assert edge["related_chunk_ids"] == "cA2,cA3"


def test_get_neighbors_batch_empty(kg):
    assert kg.get_neighbors_batch([]) == {}
    assert kg.get_neighbors_batch(["nope"]) == {"nope": []}
