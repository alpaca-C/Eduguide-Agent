# Unit tests for the numpy concept index (faiss replacement).

from __future__ import annotations

import numpy as np
import pytest

from src.knowledge.graph import ConceptNode
from src.knowledge import concept_index as ci


class FakeKG:
    def __init__(self, concepts):
        self._concepts = concepts

    def get_all_concepts(self, owner_id=""):
        return list(self._concepts)


class FakeEmbedder:
    """Deterministic 3-d embeddings; counts how often it was called."""

    _model_source = "fake-model"

    def __init__(self, table):
        self._table = table
        self.calls = 0

    def __call__(self, texts):
        self.calls += 1
        return [self._table.get(t, [0.5, 0.5, 0.5]) for t in texts]


def _concepts():
    return [
        ConceptNode(id="c1", name="数据库", description="存储数据的系统"),
        ConceptNode(id="c2", name="索引", description="加速查询的结构"),
        ConceptNode(id="c3", name="事务", description="一组操作的集合"),
    ]


def _embedder():
    return FakeEmbedder({
        "数据库: 存储数据的系统": [1.0, 0.0, 0.0],
        "索引: 加速查询的结构": [0.0, 1.0, 0.0],
        "事务: 一组操作的集合": [0.0, 0.0, 1.0],
    })


@pytest.fixture(autouse=True)
def _clean_singleton():
    ci.reset_cache_for_tests()
    yield
    ci.reset_cache_for_tests()


def test_empty_kg_returns_none():
    assert ci.ConceptIndex.get(FakeKG([]), _embedder(), persist=False) is None
    assert ci.ConceptIndex.get(None, _embedder(), persist=False) is None


def test_cosine_top_k_order_and_shape():
    idx = ci.ConceptIndex.get(FakeKG(_concepts()), _embedder(), persist=False)
    assert idx is not None

    scores, ids = idx.search(np.array([[1.0, 0.0, 0.0]]), 2)
    assert scores.shape == (1, 2)
    assert ids.shape == (1, 2)
    assert int(ids[0][0]) == 0            # 数据库 first
    assert float(scores[0][0]) == pytest.approx(1.0)
    assert float(scores[0][1]) == pytest.approx(0.0)


def test_search_accepts_flat_vector_and_clamps_k():
    idx = ci.ConceptIndex.get(FakeKG(_concepts()), _embedder(), persist=False)
    scores, ids = idx.search(np.array([0.0, 1.0, 0.0]), 99)
    assert ids.shape == (1, 3)            # clamped to index size
    assert int(ids[0][0]) == 1


def test_zero_k_returns_empty():
    idx = ci.ConceptIndex.get(FakeKG(_concepts()), _embedder(), persist=False)
    scores, ids = idx.search(np.array([1.0, 0.0, 0.0]), 0)
    assert scores.shape == (1, 0) and ids.shape == (1, 0)


def test_disk_cache_skips_reencoding(monkeypatch):
    # `pytest`'s tmp_path fixture is not usable in this sandbox (WinError 5),
    # so follow tests/unit/test_graph.py and use a plain temp dir.
    import tempfile
    from pathlib import Path

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        tmp_path = Path(tmp)
        monkeypatch.setattr(ci, "_DATA_DIR", tmp_path)
        monkeypatch.setattr(ci, "_INDEX_PATH", tmp_path / "kg_concepts.npy")
        monkeypatch.setattr(ci, "_HASH_PATH", tmp_path / "kg_concepts.npy.hash")

        first = _embedder()
        idx1 = ci.ConceptIndex.get(FakeKG(_concepts()), first, persist=True)
        assert idx1 is not None and first.calls == 1
        assert (tmp_path / "kg_concepts.npy").exists()

        ci.reset_cache_for_tests()
        second = _embedder()
        idx2 = ci.ConceptIndex.get(FakeKG(_concepts()), second)
        assert idx2 is not None
        assert second.calls == 0              # served from disk
        assert idx2.concept_ids == idx1.concept_ids
        np.testing.assert_allclose(idx2._matrix, idx1._matrix, rtol=1e-6)


def test_hash_changes_when_text_changes():
    idx1 = ci.ConceptIndex.get(FakeKG(_concepts()), _embedder(), persist=False)
    modified = _concepts()
    modified[0].description = "另一个描述"
    ci.reset_cache_for_tests()
    idx2 = ci.ConceptIndex.get(FakeKG(modified), _embedder(), persist=False)
    assert idx1.text_hash != idx2.text_hash


def test_hash_changes_when_model_changes():
    idx1 = ci.ConceptIndex.get(FakeKG(_concepts()), _embedder(), persist=False)
    other = _embedder()
    other._model_source = "other-model"
    ci.reset_cache_for_tests()
    idx2 = ci.ConceptIndex.get(FakeKG(_concepts()), other, persist=False)
    assert idx1.text_hash != idx2.text_hash


def test_embedding_failure_returns_none():
    class Boom:
        _model_source = "boom"

        def __call__(self, texts):
            raise RuntimeError("no model")

    assert ci.ConceptIndex.get(FakeKG(_concepts()), Boom(), persist=False) is None
