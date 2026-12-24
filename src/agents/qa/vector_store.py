# DocumentVectorStore — ChromaDB dense + jieba BM25 sparse hybrid search
#
# Dense:  Qwen3-Embedding-0.6B → ChromaDB (semantic, cross-lingual)
# Sparse: jieba BM25 (in-memory, keyword match)
#
# Combined via RRF (Reciprocal Rank Fusion) in rag_search.py

from __future__ import annotations

import hashlib
import logging
import os
import re
import sqlite3
import time
from collections import OrderedDict
from pathlib import Path
from threading import Lock

from chromadb.api.types import EmbeddingFunction, Documents, Embeddings

from src.chroma_client import make_client, server_url
from src.file_lock import file_lock
from src.sqlite_utils import connect as sqlite_connect

logger = logging.getLogger(__name__)


class CrossLingualEmbeddingFunction(EmbeddingFunction):
    """ChromaDB embedding function using Qwen3-Embedding-0.6B via sentence-transformers.
    Cross-lingual: Chinese queries match English documents and vice versa.
    **Lazy loading**: model not downloaded until first use.
    """

    def __init__(self):
        self._model_source = (
            os.environ.get("EMBEDDING_MODEL_PATH")
            or os.environ.get("BGE_M3_MODEL_PATH")
            or "Qwen/Qwen3-Embedding-0.6B"
        )
        self._hf_endpoint = os.environ.get("HF_ENDPOINT", "")
        self._model = None
        self._dim = None
        self._lock = None

    def _ensure_model(self):
        if self._model is not None:
            return
        import threading
        if self._lock is None:
            self._lock = threading.Lock()
        with self._lock:
            if self._model is not None:
                return
            from sentence_transformers import SentenceTransformer
            mirror_info = f" (mirror: {self._hf_endpoint})" if self._hf_endpoint else ""
            try:
                logger.info("Loading Qwen3-Embedding-0.6B from '%s'%s ...", self._model_source, mirror_info)
                self._model = SentenceTransformer(self._model_source)
                self._dim = self._model.get_sentence_embedding_dimension()
                logger.info("Qwen3-Embedding-0.6B loaded, dim=%d", self._dim)
            except Exception as e:
                if any(x in type(e).__name__ or x in str(e) for x in ["Connection", "Timeout", "WinError"]):
                    logger.error("Qwen3-Embedding download failed (network). Set HF_ENDPOINT in .env. Error: %s", e)
                raise

    @property
    def model(self):
        self._ensure_model()
        return self._model

    def __call__(self, input: Documents) -> Embeddings:
        self._ensure_model()
        embeddings = self._model.encode(input, normalize_embeddings=True, show_progress_bar=False)
        return embeddings.tolist()


class QueryEmbeddingCache:
    """Bounded per-store LRU. Keep neither question text nor search results."""

    def __init__(self, capacity: int):
        self.capacity = max(0, capacity)
        self._entries = OrderedDict()
        self._lock = Lock()

    def clear(self):
        with self._lock:
            self._entries.clear()

    def get_or_encode(self, owner_id: str, query: str, embed):
        if not self.capacity:
            return embed([query])[0]
        key = (owner_id, hashlib.sha256(query.encode("utf-8")).digest())
        with self._lock:
            if key in self._entries:
                self._entries.move_to_end(key)
                return self._entries[key].copy()

        # Avoid holding the cache lock during model inference. Concurrent
        # misses may each compute a vector, but never cache an exception.
        vector = embed([query])[0]
        with self._lock:
            self._entries[key] = vector.copy()
            self._entries.move_to_end(key)
            if len(self._entries) > self.capacity:
                self._entries.popitem(last=False)
        return vector


class DocumentVectorStore:
    """Hybrid vector store: ChromaDB (dense) + jieba BM25 (sparse).

    Incremental indexing: new chunks appended without rebuilding.
    Each chunk carries doc_filename + chapter_title metadata.
    """

    COLLECTION_NAME = "document_chunks"
    _query_cache: QueryEmbeddingCache | None = None

    def __init__(self, storage_dir: str = ""):
        if storage_dir:
            persist_dir = str(Path(storage_dir) / "chroma")
        else:
            persist_dir = os.environ.get("CHROMA_PERSIST_DIR", "").strip() or str(
                Path(__file__).resolve().parent.parent.parent.parent / "data" / "chroma"
            )
        Path(persist_dir).mkdir(parents=True, exist_ok=True)
        self._persist_dir = persist_dir
        # Cross-process change marker.  Each write bumps a counter in a tiny
        # SQLite DB next to the Chroma files; other workers compare it before
        # trusting their in-memory text/metadata mirror.
        self._state_db = str(Path(persist_dir) / ".app_store_state.db")
        self._lock_path = str(Path(persist_dir) / ".app_store.lock")

        # --- Dense: ChromaDB ---
        self._ef = CrossLingualEmbeddingFunction()
        try:
            capacity = int(os.environ.get("QUERY_EMBEDDING_CACHE_SIZE", "1024"))
        except ValueError:
            logger.warning("Invalid QUERY_EMBEDDING_CACHE_SIZE, disabling query cache")
            capacity = 0
        self._query_cache = QueryEmbeddingCache(capacity)
        self._all_texts: list[str] = []
        self._all_metas: list[dict] = []
        self._content_hashes: set[str] = set()
        self._chunk_id_map: dict[str, str] | None = None
        self._client = make_client(persist_dir)
        self._ensure_collection()
        self._cache_version = self._read_version()

        # --- Sparse: jieba BM25 (built lazily on first search) ---
        self._bm25_valid = False

    @staticmethod
    def _text_hash(text: str) -> str:
        """Deterministic content hash (MD5). Unlike Python's hash(),
        this survives process restarts, making dedup work correctly."""
        return hashlib.md5(text.encode("utf-8", errors="replace")).hexdigest()[:16]

    @classmethod
    def _chunk_hash(cls, text: str, meta: dict | None = None) -> str:
        """Content hash; non-text elements also key on their locator.

        Image chunks without captions would otherwise share the same text
        ("[图片] 图片 (第3页)") and be dropped as duplicates. The stored path
        is stable across re-imports, so it distinguishes figures without
        defeating dedup. Tables/formulas are scoped to their chapter, since
        textbooks often repeat the same formula or table layout in several
        chapters; the chapter title is stable across re-imports.
        """
        key = text
        if meta:
            owner = meta.get("owner_id", "") or ""
            element_type = meta.get("element_type")
            if element_type == "image":
                key = (f"{owner}|{meta.get('doc_filename', '')}|"
                       f"{meta.get('image_path', '')}|{text}")
            elif element_type in ("table", "formula"):
                key = (
                    f"{owner}|{meta.get('doc_filename', '')}|"
                    f"{meta.get('chapter_title', '')}"
                    f"|{element_type}|{text}"
                )
            elif owner:
                # Identical text imported by two users is two documents, not
                # a duplicate. Scope plain-text dedup by owner as well.
                key = f"{owner}|{text}"
        return cls._text_hash(key)

    def _rebuild_content_hashes(self) -> None:
        self._content_hashes = {
            self._chunk_hash(text, meta)
            for text, meta in zip(self._all_texts, self._all_metas)
        }

    # ── Cross-process change tracking ─────────────────────────────────

    def _read_version(self) -> int:
        try:
            conn = sqlite_connect(self._state_db)
            conn.execute(
                "CREATE TABLE IF NOT EXISTS state ("
                " key TEXT PRIMARY KEY, value INTEGER NOT NULL)"
            )
            row = conn.execute(
                "SELECT value FROM state WHERE key='version'"
            ).fetchone()
            conn.commit()
            conn.close()
            return int(row[0]) if row else 0
        except Exception as e:
            logger.warning("ChromaDB: version read failed: %s", e)
            return getattr(self, "_cache_version", 0)

    def _bump_version(self) -> int:
        try:
            conn = sqlite_connect(self._state_db)
            conn.execute(
                "CREATE TABLE IF NOT EXISTS state ("
                " key TEXT PRIMARY KEY, value INTEGER NOT NULL)"
            )
            conn.execute(
                "INSERT INTO state(key, value) VALUES('version', 1) "
                "ON CONFLICT(key) DO UPDATE SET value = value + 1"
            )
            conn.commit()
            row = conn.execute(
                "SELECT value FROM state WHERE key='version'"
            ).fetchone()
            conn.close()
            self._cache_version = int(row[0]) if row else 0
            return self._cache_version
        except Exception as e:
            logger.warning("ChromaDB: version bump failed: %s", e)
            return getattr(self, "_cache_version", 0)

    def _refresh_mirror(self) -> bool:
        """Reload the in-memory mirror if another process wrote the store.

        Dense queries already go straight to Chroma.  BM25, doc listings and
        the delete paths use ``_all_texts`` / ``_all_metas``, which would
        otherwise freeze at this process's startup state.
        """
        if not getattr(self, "_state_db", ""):
            return False
        current = self._read_version()
        if current == getattr(self, "_cache_version", -1):
            return False
        try:
            data = self._collection.get(include=["documents", "metadatas"])
        except Exception as e:
            logger.warning("ChromaDB: mirror refresh failed: %s", e)
            return False
        self._all_texts = list(data.get("documents") or [])
        self._all_metas = list(data.get("metadatas") or [])
        self._rebuild_content_hashes()
        self._chunk_id_map = None
        self._bm25_valid = False
        self._cache_version = current
        logger.info(
            "ChromaDB: refreshed mirror after external write (%d chunks)",
            len(self._all_texts),
        )
        return True

    # ── Tenant filter helpers ──────────────────────────────────────────

    @staticmethod
    def _where(
        owner_id: str = "",
        filter_docs: set[str] | None = None,
        extra: dict | None = None,
    ) -> dict | None:
        """Build a Chroma ``where`` clause for owner + document scope.

        ``owner_id=""`` means "no tenant filter" and is reserved for
        evaluation/scripts. Every API path passes a real owner.
        """
        clauses: list[dict] = []
        if owner_id:
            clauses.append({"owner_id": owner_id})
        if filter_docs:
            clauses.append({"doc_filename": {"$in": list(filter_docs)}})
        if extra:
            clauses.append(extra)
        if not clauses:
            return None
        if len(clauses) == 1:
            return clauses[0]
        return {"$and": clauses}

    @staticmethod
    def _meta_owner(meta: dict | None) -> str:
        return (meta or {}).get("owner_id", "") or ""

    # ── ChromaDB ───────────────────────────────────────────────

    def _retry_get_collection(self, attempts: int = 20, delay: float = 0.1):
        """Fetch the collection, tolerating transient server errors.

        When several workers start together one may see ``404`` while another
        is creating the collection, or ``409`` on its own create.  Chroma
        server can then briefly reject ``get_collection`` even though the
        collection already exists, so a single attempt is not enough.
        """
        for attempt in range(attempts):
            try:
                return self._client.get_collection(
                    name=self.COLLECTION_NAME,
                    embedding_function=self._ef,
                )
            except Exception:
                if attempt + 1 < attempts:
                    time.sleep(delay)
        return None

    def _load_existing_chunks(self) -> None:
        existing = self._collection.get(include=["documents", "metadatas"])
        if existing and existing.get("documents"):
            self._all_texts = list(existing["documents"])
            self._all_metas = list(existing.get("metadatas", []))
            self._rebuild_content_hashes()
        logger.info(
            "ChromaDB: loaded %d chunks from existing collection",
            len(self._all_texts),
        )

    def _ensure_collection(self):
        try:
            self._collection = self._client.get_collection(
                name=self.COLLECTION_NAME,
                embedding_function=self._ef,
            )
            self._load_existing_chunks()
        except Exception as _e:
            adopted = self._retry_get_collection()
            if adopted is not None:
                self._collection = adopted
                self._load_existing_chunks()
                return
            # Only create a NEW collection if one genuinely doesn't exist.
            # Silently replacing an existing collection would wipe all data.
            existing_names = [c.name for c in self._client.list_collections()]
            if self.COLLECTION_NAME in existing_names:
                logger.error(
                    "ChromaDB: collection '%s' exists but failed to load: %s. "
                    "Data is safe — fix the error above to recover.",
                    self.COLLECTION_NAME, _e,
                )
                raise
            logger.info(
                "ChromaDB: collection '%s' not found, creating new one",
                self.COLLECTION_NAME,
            )
            try:
                self._collection = self._client.create_collection(
                    name=self.COLLECTION_NAME,
                    embedding_function=self._ef,
                    metadata={"hnsw:space": "cosine"},
                )
            except Exception:
                # Another worker created it between list_collections and
                # create_collection.  Adopt theirs instead of failing startup.
                self._collection = self._retry_get_collection()
                if self._collection is None:
                    raise
                self._load_existing_chunks()

    def _matches_owner(self, meta: dict | None, owner_id: str) -> bool:
        return not owner_id or self._meta_owner(meta) == owner_id

    def remove_document(self, doc_filename: str, owner_id: str = ""):
        lock_path = getattr(self, "_lock_path", "")
        if not lock_path:
            return self._remove_document_unlocked(doc_filename, owner_id)
        with file_lock(lock_path):
            return self._remove_document_unlocked(doc_filename, owner_id)

    def _remove_document_unlocked(self, doc_filename: str, owner_id: str = ""):
        if not doc_filename:
            return
        self._refresh_mirror()
        # Debug: show what filenames exist in the store
        existing = set(m.get("doc_filename", "") for m in self._all_metas)
        logger.info("remove_document: looking for '%s', existing filenames: %s",
                     doc_filename, sorted(existing)[:10])
        keep_idx = [
            i for i, m in enumerate(self._all_metas)
            if not (m.get("doc_filename") == doc_filename
                    and self._matches_owner(m, owner_id))
        ]
        removed = len(self._all_texts) - len(keep_idx)
        if removed == 0:
            logger.warning("remove_document: no chunks found for '%s'", doc_filename)
            return
        self._all_texts = [self._all_texts[i] for i in keep_idx]
        self._all_metas = [self._all_metas[i] for i in keep_idx]
        self._rebuild_content_hashes()
        self._chunk_id_map = None
        self._invalidate_bm25()
        try:
            self._collection.delete(
                where=self._where(owner_id, extra={"doc_filename": doc_filename}),
            )
            self._bump_version()
        except Exception as e:
            logger.warning("ChromaDB delete doc '%s' failed: %s", doc_filename, e)
        logger.info("ChromaDB+BM25: removed %d chunks for '%s', %d remaining", removed, doc_filename, len(self._all_texts))

    def remove_by_chapter(
        self, doc_filename: str, chapter_title: str, owner_id: str = "",
    ) -> int:
        """Remove all chunks belonging to a specific chapter (granular delete).

        Returns the number of chunks removed.
        """
        lock_path = getattr(self, "_lock_path", "")
        if not lock_path:
            return self._remove_by_chapter_unlocked(
                doc_filename, chapter_title, owner_id,
            )
        with file_lock(lock_path):
            return self._remove_by_chapter_unlocked(
                doc_filename, chapter_title, owner_id,
            )

    def _remove_by_chapter_unlocked(
        self, doc_filename: str, chapter_title: str, owner_id: str = "",
    ) -> int:
        if not doc_filename:
            return 0

        self._refresh_mirror()
        # Find chunk IDs to delete (ChromaDB where only supports single-field,
        # so filter in Python and delete by IDs)
        ids_to_delete = []
        data = self._collection.get(include=["metadatas"])
        for cid, meta in zip(data["ids"], data["metadatas"]):
            if (meta or {}).get("doc_filename") == doc_filename and \
               (meta or {}).get("chapter_title") == chapter_title and \
               self._matches_owner(meta, owner_id):
                ids_to_delete.append(cid)

        if not ids_to_delete:
            return 0

        removed = len(ids_to_delete)
        self._chunk_id_map = None
        try:
            self._collection.delete(ids=ids_to_delete)
            self._bump_version()
        except Exception as e:
            logger.warning("ChromaDB+BM25 chapter delete failed: %s", e)
            return 0

        # Rebuild in-memory state from ChromaDB (source of truth).  Read the
        # version *before* the snapshot: if another worker writes in between,
        # we will refresh again next time rather than miss its chunks.
        version = self._read_version()
        reloaded = self._collection.get(include=["documents", "metadatas"])
        self._all_texts = list(reloaded["documents"])
        self._all_metas = list(reloaded["metadatas"])
        self._rebuild_content_hashes()
        self._cache_version = version
        self._invalidate_bm25()

        logger.info("ChromaDB+FTS: removed %d chunks for '%s' / '%s', %d remaining",
                     removed, doc_filename, chapter_title, len(self._all_texts))
        return removed

    def get_imported_chapter_titles(
        self, doc_filename: str, owner_id: str = "",
    ) -> set[str]:
        """Return chapter titles that have chunks in the vector store."""
        try:
            results = self._collection.get(
                where=self._where(owner_id, extra={"doc_filename": doc_filename}),
                include=["metadatas"],
            )
            titles = set()
            for m in (results.get("metadatas") or []):
                t = (m or {}).get("chapter_title", "")
                if t:
                    titles.add(t)
            logger.info(
                "VS.get_imported_chapter_titles(%s): %d metas → %d titles: %s",
                doc_filename, len(results.get("metadatas") or []),
                len(titles), list(titles)[:5],
            )
            return titles
        except Exception as _e:
            logger.warning("VS.get_imported_chapter_titles failed: %s", _e)
            return set()

    def get_document_outline(self, doc_filename: str, owner_id: str = "") -> list[str]:
        """Chapter titles of an imported document, in document order.

        ``get_imported_chapter_titles`` returns a set (fine for the detection
        UI); an outline handed to the LLM has to keep the reading order, so
        this sorts by the ``_Ch<chapter>_<index>`` id.
        """
        try:
            results = self._collection.get(
                where=self._where(owner_id, extra={"doc_filename": doc_filename}),
                include=["metadatas"],
            )
        except Exception as e:
            logger.warning("VS.get_document_outline failed: %s", e)
            return []

        first_seen: dict[str, tuple[int, int]] = {}
        for cid, meta in zip(results.get("ids") or [], results.get("metadatas") or []):
            title = (meta or {}).get("chapter_title", "")
            if not title or title in first_seen:
                continue
            m = re.search(r"_Ch(\d+)_(\d+)", cid or "")
            # Unnumbered chapters hash into huge ids; keep them after the
            # numbered ones instead of mixing them into the sequence.
            first_seen[title] = (
                (int(m.group(1)), int(m.group(2))) if m else (10 ** 12, 0)
            )
        return [t for t, _ in sorted(first_seen.items(), key=lambda kv: kv[1])]

    def get_chunks_by_chapter(
        self, doc_filename: str, owner_id: str = "",
    ) -> dict[str, list[dict]]:
        """All chunks of a document grouped by chapter, each group in reading order.

        Used to summarize a chapter from exactly the text that was imported —
        no re-parsing, no second source of truth.
        """
        try:
            results = self._collection.get(
                where=self._where(owner_id, extra={"doc_filename": doc_filename}),
                include=["documents", "metadatas"],
            )
        except Exception as e:
            logger.warning("VS.get_chunks_by_chapter failed: %s", e)
            return {}

        grouped: dict[str, list[tuple[tuple[int, int], dict]]] = {}
        for cid, doc, meta in zip(
            results.get("ids") or [],
            results.get("documents") or [],
            results.get("metadatas") or [],
        ):
            if not doc:
                continue
            meta = meta or {}
            title = meta.get("chapter_title", "")
            if not title:
                continue
            m = re.search(r"_Ch(\d+)_(\d+)", cid or "")
            order = (int(m.group(1)), int(m.group(2))) if m else (
                10 ** 12, int(meta.get("chunk_index", 0) or 0)
            )
            grouped.setdefault(title, []).append((order, {
                "chunk_id": cid,
                "text": doc,
                "doc_filename": meta.get("doc_filename", ""),
                "chapter_title": title,
                "chunk_index": int(meta.get("chunk_index") or 0),
                # Page locators are what the notes renderer turns into [p.12].
                "page_start": int(meta.get("page_start") or 0),
                "page_end": int(meta.get("page_end") or 0),
            }))

        return {
            title: [c for _, c in sorted(items, key=lambda x: x[0])]
            for title, items in grouped.items()
        }

    def has_document(self, doc_filename: str, owner_id: str = "") -> bool:
        """Check if any chunks exist for this document."""
        if getattr(self, "_state_db", ""):
            self._refresh_mirror()
        return any(
            m.get("doc_filename") == doc_filename
            and self._matches_owner(m, owner_id)
            for m in self._all_metas
        )

    def index_chunks(self, chunks: list[dict], doc_id: str = "", owner_id: str = ""):
        lock_path = getattr(self, "_lock_path", "")
        if not lock_path:
            return self._index_chunks_unlocked(chunks, doc_id, owner_id)
        # Serialize the dedupe → id assignment → add sequence across workers.
        # The embedding call happens inside the lock on purpose: another
        # import may add the same chunks, and the second pass must see them.
        with file_lock(lock_path, timeout=600.0):
            return self._index_chunks_unlocked(chunks, doc_id, owner_id)

    def _index_chunks_unlocked(
        self, chunks: list[dict], doc_id: str = "", owner_id: str = "",
    ):
        if not chunks:
            return
        valid = [c for c in chunks if c.get("text", "").strip()]
        if not valid:
            return
        self._refresh_mirror()
        # Dedup
        new_entries: list[dict] = []
        for c in valid:
            text = c["text"][:2000]
            h = self._chunk_hash(text, {
                "element_type": c.get("element_type", "text"),
                "doc_filename": c.get("doc_filename", ""),
                "chapter_title": c.get("chapter_title", ""),
                "image_path": (c.get("metadata") or {}).get("image_path", ""),
                "owner_id": owner_id,
            })
            if h not in self._content_hashes:
                self._content_hashes.add(h)
                new_entries.append({**c, "text": text})
        if not new_entries:
            logger.info("ChromaDB: all %d chunks already indexed", len(valid))
            return
        skipped = len(valid) - len(new_entries)
        new_texts = [c["text"] for c in new_entries]
        new_metas = []
        for c in new_entries:
            meta = {
                "doc_filename": c.get("doc_filename", ""),
                "chapter_title": c.get("chapter_title", ""),
                "chunk_index": c.get("chunk_index", 0),
                "element_type": c.get("element_type", "text"),
                "owner_id": owner_id,
            }
            # Chroma stores flat scalars only; keep the image locator so an
            # image chunk can be traced back to storage/images/{book}/.
            src_meta = c.get("metadata") or {}
            for key in (
                "image_path", "page", "caption", "offset", "paragraph_index",
                "rows", "cols", "table_index", "display",
                "char_start", "char_end",
                "page_start", "page_end", "page_image_path", "page_image_paths",
            ):
                value = src_meta.get(key)
                if isinstance(value, (str, int, float, bool)) and value != "":
                    meta[key] = value
            new_metas.append(meta)

        # Dense: ChromaDB
        # Use provided chunk_id when available (BEIR eval needs BEIR doc_ids),
        # otherwise auto-generate sequential IDs.
        self._all_texts.extend(new_texts)
        self._all_metas.extend(new_metas)
        embeddings = self._ef(new_texts)
        existing_count = self._collection.count()

        # Load existing IDs from ChromaDB to prevent cross-batch collisions
        # (e.g. processing Ch2 after Ch6 already indexed — both start from _0)
        try:
            existing_ids = set(self._collection.get(include=[])["ids"])
        except Exception:
            existing_ids = set()

        # Generate unique IDs — handle multi-chapter processing where
        # the same filename produces duplicate chunk_ids.
        seen_ids: set[str] = set(existing_ids)  # pre-seed with existing
        new_ids = []
        for i, c in enumerate(new_entries):
            base_id = str(c.get("chunk_id") or f"chunk_{existing_count + i}")
            # Chunk ids are derived from the filename + chapter + index, so two
            # users importing the same book would generate identical ids.
            # Namespace by owner to keep both copies in one collection.
            if owner_id and not base_id.startswith(f"{owner_id}:"):
                base_id = f"{owner_id}:{base_id}"
            cid = base_id
            suffix = 1
            while cid in seen_ids:
                cid = f"{base_id}_v{suffix}"
                suffix += 1
            seen_ids.add(cid)
            new_ids.append(cid)

        self._collection.add(ids=new_ids, documents=new_texts, metadatas=new_metas, embeddings=embeddings)
        self._bump_version()
        self._chunk_id_map = None

        # Sparse: invalidate BM25 index — rebuilt lazily on next search
        self._invalidate_bm25()

        logger.info("ChromaDB+BM25: +%d new (skipped %d), total %d",
                     len(new_ids), skipped, len(self._all_texts))

    # ── Dense search ───────────────────────────────────────────

    def _search_dense(
        self, query: str, top_k: int = 10,
        filter_docs: set[str] | None = None, owner_id: str = "",
    ) -> list[dict]:
        try:
            where_filter = self._where(owner_id, filter_docs)
            query_embedding = (
                self._query_cache.get_or_encode(owner_id, query, self._ef)
                if self._query_cache is not None else self._ef([query])[0]
            )
            kwargs = dict(n_results=top_k)
            if where_filter:
                kwargs["where"] = where_filter
            results = self._collection.query(query_embeddings=[query_embedding], **kwargs)
            docs = results.get("documents", [[]])[0]
            metas = results.get("metadatas", [[]])[0]
            ids = results.get("ids", [[]])[0]
            out = []
            for i, d in enumerate(docs):
                if d:
                    meta = metas[i] if i < len(metas) and metas[i] else {}
                    out.append({
                        "chunk_id": ids[i] if i < len(ids) else "",
                        "text": d,
                        "doc_filename": meta.get("doc_filename", ""),
                        "chapter_title": meta.get("chapter_title", ""),
                        "element_type": meta.get("element_type", "text"),
                        "metadata": dict(meta),
                        "source": "dense",
                    })
            return out
        except Exception as e:
            logger.warning("Dense search failed: %s", e)
            return []

    # ── Sparse search (FTS5) ───────────────────────────────────

        # ── Sparse search (jieba BM25, in-memory) ────────────────────

    @staticmethod
    def _bm25_cache_path() -> Path:
        return Path(__file__).resolve().parents[3] / "data" / "chroma" / "bm25_cache.db"

    def _invalidate_bm25(self) -> None:
        """Drop the in-memory and persisted BM25 index.

        ``_search_sparse`` reloads the persisted cache whenever ``_bm25_valid``
        is False, so clearing the flag alone would resurrect the *old* index
        after an add or delete (measured: cache file from July still serving
        imports made in October). Delete the cache row as well; the next search
        rebuilds from the current Chroma contents.
        """
        self._bm25_valid = False
        try:
            path = self._bm25_cache_path()
            if not path.exists():
                return
            conn = sqlite_connect(path)
            conn.execute("CREATE TABLE IF NOT EXISTS bm25 (key TEXT PRIMARY KEY, data BLOB)")
            conn.execute("DELETE FROM bm25 WHERE key='index'")
            conn.commit()
            conn.close()
        except Exception as e:
            logger.warning("[BM25] cache invalidation failed: %s", e)

    def _build_bm25(self):
        """Build in-memory jieba BM25 index from all chunk texts."""
        import math, re
        from collections import defaultdict
        import jieba as _jieba

        if getattr(self, "_state_db", ""):
            self._refresh_mirror()

        idx = defaultdict(lambda: defaultdict(float))
        self._bm25_docs: dict[str, dict] = {}
        doc_count = 0
        total_len = 0

        ids = self._collection.get(include=[])['ids']
        for i, (text, meta) in enumerate(zip(self._all_texts, self._all_metas)):
            cid = ids[i] if i < len(ids) else f"chunk_{i}"
            clean = re.sub(r'(?<=[一-鿿]) +(?=[一-鿿])', '', text or '')
            words = [w.strip() for w in _jieba.cut(clean) if len(w.strip()) >= 2]
            self._bm25_docs[cid] = {
                'text': clean, 'doc_filename': meta.get('doc_filename', ''),
                'chapter_title': meta.get('chapter_title', ''),
                'element_type': meta.get('element_type', 'text'),
                'metadata': dict(meta),
                'word_count': len(words),
            }
            for w in set(words):
                idx[w][cid] = words.count(w)
            doc_count += 1
            total_len += len(words)

        self._bm25_idx = idx
        self._bm25_N = doc_count
        self._bm25_avgdl = total_len / max(1, doc_count)
        self._bm25_valid = True
        logger.info("BM25 index built: %d docs, avg len=%.1f tokens", doc_count, self._bm25_avgdl)
        # Persist to SQLite for hot restart
        try:
            import pickle, sqlite3
            db_path = self._bm25_cache_path()
            logger.info("[BM25] saving cache to %s", db_path)
            conn = sqlite_connect(db_path)
            conn.execute("CREATE TABLE IF NOT EXISTS bm25 (key TEXT PRIMARY KEY, data BLOB)")
            version = getattr(self, "_cache_version", 0)
            data_blob = pickle.dumps(
                (version, dict(self._bm25_idx), self._bm25_docs,
                 self._bm25_N, self._bm25_avgdl),
                protocol=4,
            )
            conn.execute("INSERT OR REPLACE INTO bm25 (key, data) VALUES (?, ?)", ("index", data_blob))
            conn.commit(); conn.close()
            logger.info("[BM25] cache saved: %d KB", len(data_blob) // 1024)
        except Exception as e:
            logger.warning("[BM25] save failed: %s", e)

    def _search_sparse(
        self, query: str, top_k: int = 10,
        filter_docs: set[str] | None = None, owner_id: str = "",
    ) -> list[dict]:
        """jieba BM25 keyword search (in-memory)."""
        import math, re
        import jieba as _jieba

        if getattr(self, "_state_db", ""):
            self._refresh_mirror()

        if not getattr(self, '_bm25_valid', False):
            # Try load persisted BM25 first
            try:
                import pickle
                db_path = self._bm25_cache_path()
                conn = sqlite_connect(db_path)
                row = conn.execute("SELECT data FROM bm25 WHERE key='index'").fetchone()
                conn.close()
                if row:
                    payload = pickle.loads(row[0])
                    if len(payload) == 5:
                        version, idx, docs, n, avgdl = payload
                        if version == getattr(self, "_cache_version", 0):
                            self._bm25_idx = idx
                            self._bm25_docs = docs
                            self._bm25_N = n
                            self._bm25_avgdl = avgdl
                            self._bm25_valid = True
                            logger.info("BM25 loaded from cache: %d docs", self._bm25_N)
            except Exception: pass
        if not getattr(self, '_bm25_valid', False):
            self._build_bm25()

        clean = re.sub(r'(?<=[一-鿿]) +(?=[一-鿿])', '', query)
        qwords = [w.strip() for w in _jieba.cut(clean) if len(w.strip()) >= 2]
        if not qwords:
            return []

        k1, b = 1.5, 0.75
        scores: dict[str, float] = {}
        for qw in qwords:
            if qw not in self._bm25_idx:
                continue
            idf = math.log((self._bm25_N - len(self._bm25_idx[qw]) + 0.5)
                          / (len(self._bm25_idx[qw]) + 0.5) + 1)
            for cid, tf in self._bm25_idx[qw].items():
                doc = self._bm25_docs.get(cid)
                if not doc:
                    continue
                if filter_docs and doc.get('doc_filename', '') not in filter_docs:
                    continue
                if owner_id and (doc.get('metadata') or {}).get('owner_id', '') != owner_id:
                    continue
                dl = doc['word_count']
                bm25_score = idf * (tf * (k1 + 1)) / (tf + k1 * (1 - b + b * dl / self._bm25_avgdl))
                scores[cid] = scores.get(cid, 0.0) + bm25_score

        sorted_items = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
        return [{
            'chunk_id': cid,
            'text': self._bm25_docs[cid]['text'][:200],
            'doc_filename': self._bm25_docs[cid]['doc_filename'],
            'chapter_title': self._bm25_docs[cid]['chapter_title'],
            'element_type': self._bm25_docs[cid].get('element_type', 'text'),
            'metadata': dict(self._bm25_docs[cid].get('metadata') or {}),
            'score': score, 'source': 'sparse',
        } for cid, score in sorted_items]

    def search(
        self, query: str, top_k: int = 5,
        filter_docs: set[str] | None = None, owner_id: str = "",
    ) -> list[dict]:
        """Returns dense results only (backward compat). For hybrid, use search_hybrid()."""
        return self._search_dense(query, top_k, filter_docs, owner_id=owner_id)

    def search_hybrid(
        self, query: str, top_k: int = 5,
        filter_docs: set[str] | None = None, owner_id: str = "",
    ) -> dict:
        """Returns dict with 'dense', 'sparse' keyed result lists for RRF fusion."""
        return {
            "dense": self._search_dense(query, top_k * 2, filter_docs, owner_id=owner_id),
            "sparse": self._search_sparse(query, top_k * 2, filter_docs, owner_id=owner_id),
        }

    # ── Chunk lookup by id (for graph candidates) ──────────────

    def _id_map(self) -> dict[str, str]:
        """normalized id -> stored id, cached.

        `index_chunks` suffixes a base id with `_v1`, `_v2`... when the same
        chapter is imported twice, so a chunk id recorded in the KG may not be
        the id Chroma actually stored.
        """
        if self._chunk_id_map is None:
            try:
                stored = self._collection.get(include=[])["ids"]
            except Exception as e:
                logger.warning("ChromaDB: id map build failed: %s", e)
                stored = []
            mapping: dict[str, str] = {}
            for cid in stored:
                mapping.setdefault(cid, cid)
                mapping.setdefault(re.sub(r"_v\d+$", "", cid), cid)
            self._chunk_id_map = mapping
        return self._chunk_id_map

    def get_all_chunk_ids(self, owner_id: str = "") -> set[str]:
        try:
            kwargs: dict = {"include": []}
            where = self._where(owner_id)
            if where:
                kwargs["where"] = where
            return set(self._collection.get(**kwargs)["ids"])
        except Exception as e:
            logger.warning("ChromaDB: get_all_chunk_ids failed: %s", e)
            return set()

    def get_chunks_by_ids(
        self, ids: list[str], owner_id: str = "",
    ) -> dict[str, dict]:
        """Fetch chunks by id, keyed by the id Chroma returned.

        Missing ids are simply absent from the result — callers decide whether
        to fall back or drop the candidate.
        """
        wanted = [cid for cid in dict.fromkeys(ids or []) if cid]
        if not wanted:
            return {}

        def _fetch(batch: list[str]) -> dict[str, dict]:
            if not batch:
                return {}
            try:
                got = self._collection.get(
                    ids=batch, include=["documents", "metadatas"],
                )
            except Exception as e:
                logger.warning("ChromaDB: get by ids failed: %s", e)
                return {}
            out: dict[str, dict] = {}
            for cid, doc, meta in zip(
                got.get("ids") or [], got.get("documents") or [],
                got.get("metadatas") or [],
            ):
                if not doc:
                    continue
                meta = meta or {}
                if owner_id and (meta.get("owner_id", "") or "") != owner_id:
                    continue
                out[cid] = {
                    "chunk_id": cid,
                    "text": doc,
                    "doc_filename": meta.get("doc_filename", ""),
                    "chapter_title": meta.get("chapter_title", ""),
                    "element_type": meta.get("element_type", "text"),
                    "metadata": dict(meta),
                }
            return out

        found = _fetch(wanted)
        if len(found) < len(wanted):
            id_map = self._id_map()
            resolved = [
                id_map[cid] for cid in wanted
                if cid not in found and cid in id_map and id_map[cid] not in found
            ]
            found.update(_fetch(list(dict.fromkeys(resolved))))
        return found

    def get_doc_names(self, owner_id: str = "") -> list[str]:
        if getattr(self, "_state_db", ""):
            self._refresh_mirror()
        names: set[str] = set()
        for m in self._all_metas:
            fn = m.get("doc_filename", "")
            if fn and self._matches_owner(m, owner_id):
                names.add(fn)
        return sorted(names)

    def clear(self, owner_id: str = ""):
        """Drop every chunk, or only one owner's chunks."""
        lock_path = getattr(self, "_lock_path", "")
        if not lock_path:
            return self._clear_unlocked(owner_id)
        with file_lock(lock_path):
            return self._clear_unlocked(owner_id)

    def _clear_unlocked(self, owner_id: str = ""):
        if owner_id:
            try:
                self._collection.delete(where={"owner_id": owner_id})
                self._bump_version()
            except Exception as e:
                logger.debug("Collection owner delete: %s", e)
            # Reload the in-memory mirror from Chroma (source of truth).
            version = self._read_version()
            reloaded = self._collection.get(include=["documents", "metadatas"])
            self._all_texts = list(reloaded["documents"])
            self._all_metas = list(reloaded["metadatas"])
            self._content_hashes = set()
            self._rebuild_content_hashes()
            self._cache_version = version
            self._chunk_id_map = None
            self._invalidate_bm25()
            return
        try:
            self._client.delete_collection(self.COLLECTION_NAME)
        except Exception as e:
            logger.debug("Collection delete: %s", e)
        self._all_texts = []
        self._all_metas = []
        self._content_hashes = set()
        self._chunk_id_map = None
        self._invalidate_bm25()
        self._ensure_collection()
        self._bump_version()
