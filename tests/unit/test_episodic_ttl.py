# Unit tests for episodic-memory retention (TTL) and model-path resolution.
#
# ChromaDB is disabled in these tests: the TTL contract is enforced in
# SQLite/recall, so no embedding model is needed.

from __future__ import annotations

import shutil
import sqlite3
import tempfile
import time
from pathlib import Path

import pytest

from src.memory.episodic import EpisodicMemory, Episode


@pytest.fixture
def storage_dir():
    # pytest's tmp_path is unusable on this Windows host (PermissionError
    # on the session temp dir), so create a plain temp directory.
    path = Path(tempfile.mkdtemp(prefix="episodic-test-"))
    yield path
    shutil.rmtree(path, ignore_errors=True)


def _make_episodic(storage_dir, **kwargs) -> EpisodicMemory:
    kwargs.setdefault("enable_chroma", False)
    return EpisodicMemory(storage_dir=str(storage_dir), **kwargs)


def _backdate(em: EpisodicMemory, episode_id: str, days: float):
    with sqlite3.connect(em._db_path) as conn:
        conn.execute(
            "UPDATE episodes SET created_at = ? WHERE id = ?",
            (time.time() - days * 86400, episode_id),
        )
        conn.commit()


def test_expired_episode_is_purged_from_sqlite(storage_dir):
    em = _make_episodic(storage_dir, ttl_days=30, purge_interval_hours=0)
    keep_id = em.record({"question": "fresh", "route": "reasoning"})
    old_id = em.record({"question": "stale", "route": "calculating"})
    _backdate(em, old_id, 40)

    assert em.purge_expired(force=True) == 1
    assert em.get(old_id) is None
    assert em.get(keep_id) is not None
    assert em.stats()["total_episodes"] == 1


def test_ttl_zero_keeps_everything(storage_dir):
    em = _make_episodic(storage_dir, ttl_days=0, purge_interval_hours=0)
    ep_id = em.record({"question": "immortal", "route": "reasoning"})
    _backdate(em, ep_id, 3650)

    assert em.purge_expired(force=True) == 0
    assert em.get(ep_id) is not None


def test_purge_respects_interval_unless_forced(storage_dir):
    em = _make_episodic(storage_dir, ttl_days=30, purge_interval_hours=24)
    ep_id = em.record({"question": "stale", "route": "reasoning"})
    _backdate(em, ep_id, 40)
    # record() already ran _maybe_purge and set _last_purge to now.
    assert em.purge_expired() == 0
    assert em.get(ep_id) is not None

    assert em.purge_expired(force=True) == 1
    assert em.get(ep_id) is None


def test_list_hides_expired_before_purge(storage_dir):
    em = _make_episodic(storage_dir, ttl_days=30, purge_interval_hours=24)
    keep_id = em.record({"question": "fresh", "route": "reasoning"})
    old_id = em.record({"question": "stale", "route": "reasoning"})
    _backdate(em, old_id, 40)

    listed = em.list(limit=10)
    assert [ep.id for ep in listed] == [keep_id]


def test_is_expired_handles_missing_timestamp(storage_dir):
    em = _make_episodic(storage_dir, ttl_days=30)
    assert em._is_expired(Episode(id="x", created_at=0.0)) is True
    assert em._is_expired(Episode(id="y", created_at=time.time())) is False


def test_legacy_text_timestamp_is_coerced_to_float():
    row = [""] * 20
    row[0] = "legacy"
    row[1] = "old question"
    row[2] = "complex"
    row[3] = "{}"  # marks the old 20-column schema
    row[10] = "1700000000.5"

    ep = Episode.from_row(tuple(row))
    assert isinstance(ep.created_at, float)
    assert ep.created_at == 1_700_000_000.5


def test_explicit_model_path_is_used(storage_dir):
    model_dir = storage_dir / "model"
    model_dir.mkdir()
    em = _make_episodic(
        storage_dir, embedding_model_path=str(model_dir),
    )
    assert em._resolve_model_source() == str(model_dir)


def test_hf_model_id_is_left_untouched(storage_dir, monkeypatch):
    monkeypatch.delenv("EMBEDDING_MODEL_PATH", raising=False)
    monkeypatch.delenv("BGE_M3_MODEL_PATH", raising=False)
    em = _make_episodic(storage_dir)
    assert em._resolve_model_source() == "Qwen/Qwen3-Embedding-0.6B"
