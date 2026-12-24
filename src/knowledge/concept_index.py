"""Cosine index over KG concept texts — numpy only, no faiss.

faiss is an optional extra and is not installed in this project's venv, so the
two previous implementations (`rag_search._ensure_kg_faiss` and
`ProjectRetriever._ensure_faiss_index`) always failed with ImportError.  Every
KG-dependent path then degraded silently: semantic concept lookup fell back to
SQL LIKE, the eval's concept hints came back empty, and the graph strategy
returned no candidates at all.

This index duck-types the small part of `faiss.IndexFlatIP` those callers use
(`.search()` returning `(scores, indices)` with shape `(1, k)`), so the call
sites only need their `_ensure_*` bodies replaced.

Scale: a few thousand concepts x 1024 floats is a few MB — a full matmul costs
well under a millisecond, and it is cached in-process and on disk.
"""

from __future__ import annotations

import hashlib
import logging
import os
import threading
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)

_DATA_DIR = Path(__file__).resolve().parents[2] / "data"
_INDEX_PATH = _DATA_DIR / "kg_concepts.npy"
_HASH_PATH = _DATA_DIR / "kg_concepts.npy.hash"

# One index per owner.  The matrix must only contain that tenant's concepts,
# so a single process-wide instance cannot be shared.
_instances: dict[str, "ConceptIndex"] = {}
_hashes: dict[str, str] = {}
_lock = threading.Lock()


def _cache_paths(owner_id: str) -> tuple[Path, Path]:
    """On-disk cache paths for one owner.

    The legacy (unscoped) owner keeps the historical filenames so existing
    caches and the evaluation scripts' path overrides keep working.
    """
    if not owner_id:
        return _INDEX_PATH, _HASH_PATH
    tag = hashlib.sha1(owner_id.encode("utf-8")).hexdigest()[:12]
    return (
        _DATA_DIR / f"kg_concepts_{tag}.npy",
        _DATA_DIR / f"kg_concepts_{tag}.npy.hash",
    )


def _model_id(embed_fn) -> str:
    """Best-effort identity of the embedding model, for cache invalidation."""
    for attr in ("_model_source", "model_id", "model_name_or_path"):
        value = getattr(embed_fn, attr, None)
        if isinstance(value, str) and value:
            return value
    return type(embed_fn).__name__


def _concept_text(concept) -> str:
    # Must stay identical to the format used by rag_search and the eval
    # retriever, otherwise a cached matrix would not match fresh queries.
    return f"{concept.name or ''}: {concept.description or ''}"


class ConceptIndex:
    """Row-normalized concept matrix with cosine top-k search."""

    def __init__(self, concept_ids: list[str], matrix: np.ndarray, text_hash: str):
        self._ids = list(concept_ids)
        self._matrix = matrix
        self._hash = text_hash

    @property
    def concept_ids(self) -> list[str]:
        return self._ids

    @property
    def text_hash(self) -> str:
        return self._hash

    @property
    def size(self) -> int:
        return len(self._ids)

    def search(self, query_vec, top_k: int) -> tuple[np.ndarray, np.ndarray]:
        """Cosine top-k, mirroring `faiss.IndexFlatIP.search`.

        `query_vec` may be `(d,)` or `(1, d)`. Returns `scores` and `indices`,
        both shape `(1, k)` with `k = min(top_k, size)`.
        """
        q = np.asarray(query_vec, dtype="float32").reshape(-1)
        norm = float(np.linalg.norm(q))
        if norm > 0:
            q = q / norm

        n = len(self._ids)
        k = min(max(int(top_k), 0), n)
        if k == 0:
            return np.zeros((1, 0), dtype="float32"), np.zeros((1, 0), dtype="int64")

        scores = self._matrix @ q
        if k < n:
            # argpartition is O(n); sort only the k survivors.
            top = np.argpartition(-scores, k - 1)[:k]
        else:
            top = np.arange(n)
        order = np.argsort(-scores[top], kind="stable")
        idx = top[order].astype("int64")
        return scores[idx].reshape(1, -1).astype("float32"), idx.reshape(1, -1)

    # ── construction / cache ─────────────────────────────────────────

    @classmethod
    def get(cls, kg, embed_fn, *, persist: bool = True,
            owner_id: str = "") -> "ConceptIndex | None":
        """Return the owner's index, building or loading it if needed.

        Returns None when the KG has no concepts or the embeddings cannot be
        computed — callers keep their existing fallbacks for that case.
        """
        if kg is None or embed_fn is None:
            return None

        try:
            concepts = kg.get_all_concepts(owner_id=owner_id)
        except Exception as e:
            logger.warning("[concept-index] get_all_concepts failed: %s", e)
            return None
        if not concepts:
            return None

        texts = [_concept_text(c) for c in concepts]
        ids = [c.id for c in concepts]
        digest = hashlib.md5(
            (_model_id(embed_fn) + "|" + "|".join(
                f"{cid}\x1f{text}" for cid, text in zip(ids, texts)
            )).encode("utf-8")
        ).hexdigest()

        if _instances.get(owner_id) is not None and _hashes.get(owner_id) == digest:
            return _instances[owner_id]

        with _lock:
            cached = _instances.get(owner_id)
            if cached is not None and _hashes.get(owner_id) == digest:
                return cached

            index_path, hash_path = _cache_paths(owner_id)
            matrix = (
                cls._load_from_disk(digest, index_path, hash_path)
                if persist else None
            )
            if matrix is not None and matrix.shape[0] != len(ids):
                matrix = None
            if matrix is None:
                matrix = cls._encode(
                    texts, embed_fn, digest, persist, index_path, hash_path,
                )

            if matrix is None:
                return None
            if matrix.shape[0] != len(ids):
                logger.warning(
                    "[concept-index] row mismatch: %d vectors vs %d concepts",
                    matrix.shape[0], len(ids),
                )
                return None

            _instances[owner_id] = cls(ids, matrix, digest)
            _hashes[owner_id] = digest
            logger.info("[concept-index] ready: %d concepts, dim=%d",
                        len(ids), matrix.shape[1])
            return _instances[owner_id]

    @staticmethod
    def _encode(texts: list[str], embed_fn, digest: str, persist: bool,
                index_path: Path, hash_path: Path) -> np.ndarray | None:
        try:
            emb = np.asarray(embed_fn(texts), dtype="float32")
        except Exception as e:
            logger.warning("[concept-index] embedding failed: %s", e)
            return None
        if emb.ndim != 2 or emb.shape[0] != len(texts):
            logger.warning("[concept-index] unexpected embedding shape %s", emb.shape)
            return None
        norms = np.linalg.norm(emb, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        emb = emb / norms

        if persist:
            suffix = f".{os.getpid()}.{threading.get_ident()}"
            tmp_matrix = index_path.with_name(f".{index_path.name}.{suffix}.tmp.npy")
            tmp_hash = hash_path.with_name(f".{hash_path.name}.{suffix}.tmp")
            try:
                index_path.parent.mkdir(parents=True, exist_ok=True)
                # Multiple workers can rebuild the same owner's index after a
                # KG change. Write to a unique temp file and replace atomically
                # so a concurrent reader never sees a half-written matrix.
                with open(tmp_matrix, "wb") as fh:
                    np.save(fh, emb)
                os.replace(tmp_matrix, index_path)

                tmp_hash.write_text(digest, encoding="utf-8")
                os.replace(tmp_hash, hash_path)
                logger.info("[concept-index] saved %s (%d x %d)",
                            index_path, *emb.shape)
            except Exception as e:  # a read-only data dir must not break search
                logger.warning("[concept-index] cache write failed: %s", e)
                for tmp in (tmp_matrix, tmp_hash):
                    try:
                        tmp.unlink(missing_ok=True)
                    except OSError:
                        pass
        return emb

    @staticmethod
    def _load_from_disk(digest: str, index_path: Path,
                        hash_path: Path) -> np.ndarray | None:
        try:
            if not (index_path.exists() and hash_path.exists()):
                return None
            if hash_path.read_text(encoding="utf-8").strip() != digest:
                return None
            matrix = np.load(index_path)
            if matrix.ndim != 2:
                return None
            logger.info("[concept-index] loaded from cache: %s", index_path)
            return matrix.astype("float32")
        except Exception as e:
            logger.warning("[concept-index] cache load failed: %s", e)
            return None


def reset_cache_for_tests():
    """Drop the in-process instances (tests mutate the KG between cases)."""
    _instances.clear()
    _hashes.clear()
