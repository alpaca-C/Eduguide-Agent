# EpisodicMemory — cross-session experience recording and recall
#
# Stores structured episodes (tasks, actions, observations, outcomes, reflections)
# for future recall. NOT a cache — episodes persist and accumulate knowledge.
#
# Storage: SQLite (structured data) + ChromaDB (vector search for semantic recall)
#
# Usage:
#   em = EpisodicMemory()
#   ep_id = em.record({
#       "task": {"goal": "优化RAG", "type": "system_optimization"},
#       "context": {"system": "RAG Agent", "vector_store": "Chroma"},
#       "actions": [{"type": "experiment", "action": "add sparse"}],
#       "observations": ["sparse improves recall"],
#       "outcome": {"decision": "dense+sparse hybrid", "success": True},
#       "reflection": {"lesson": "supplement > replace", "avoid": "heavy reranker"},
#   })
#   episodes = em.recall("RAG检索优化", top_k=5)

from __future__ import annotations

import json
import logging
import os
import sqlite3
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from src.sqlite_utils import connect as sqlite_connect

logger = logging.getLogger(__name__)

# Relative model paths in .env (e.g. "models/qwen3-embedding") must resolve
# against the project root, not whatever cwd the process happened to start in.
PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _as_float(value, default: float = 0.0) -> float:
    """Coerce legacy TEXT timestamps / NULLs to float without raising."""
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


# ── Data model ──────────────────────────────────────────────────────────────

@dataclass
class Episode:
    """A single recorded experience. Only fields that Agents can consume.

    When this episode appears in GSSC State section, every field answers:
      "What can the Agent do with this information?"

    Core:
        id, user_id, session_id, created_at
        question:  the original user question (used for semantic recall matching)
        route:     reasoning | calculating | trivial

    Success pattern (always populated):
        sub_questions: Planner's decomposition — seed for future similar questions
        keywords:      actual search terms used — Rewriter can reuse
        rounds:        rounds taken to reach sufficient answer

    Failure lesson (only filled when Reflector returned INSUFFICIENT):
        insufficiency_type: plan | knowledge | reasoning — determines repair path
        insight:            what was missing / what went wrong (one-liner)
        fix:                suggested search query to try next time
    """
    id: str
    user_id: str = ""
    session_id: str = ""
    created_at: float = 0.0

    question: str = ""
    route: str = ""

    # Success pattern
    sub_questions: list[str] = field(default_factory=list)
    keywords: list[str] = field(default_factory=list)
    rounds: int = 0

    # Failure lesson
    insufficiency_type: str = ""  # plan | knowledge | reasoning | ""
    insight: str = ""
    fix: str = ""

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "user_id": self.user_id,
            "session_id": self.session_id,
            "created_at": self.created_at,
            "question": self.question,
            "route": self.route,
            "sub_questions": self.sub_questions,
            "keywords": self.keywords,
            "rounds": self.rounds,
            "insufficiency_type": self.insufficiency_type,
            "insight": self.insight,
            "fix": self.fix,
        }

    @classmethod
    def from_row(cls, row: tuple) -> "Episode":
        """Reconstruct from SQLite row. Handles both old (20-col) and new (13-col) rows."""
        n = len(row)
        # New format: 13 columns (id,question,route,sub_q,keywords,rounds,
        #              ins_type,insight,fix,user_id,session_id,created_at,...)
        # Old format: 20 columns with task_goal at [1], task_type at [2], etc.
        # Detect: if column 3 is JSON (old context_json), use old parser
        col3 = row[3] if n > 3 else ""
        if col3 and (col3.startswith("{") or col3.startswith("[")):
            # Old format — map to new fields
            def _j(val, default=None):
                if val is None:
                    return default
                try:
                    return json.loads(val)
                except (json.JSONDecodeError, TypeError):
                    return default
            return cls(
                id=row[0],
                question=row[1] if n > 1 else "",           # old task_goal
                route=row[2] if n > 2 else "",              # old task_type
                sub_questions=[],                            # old didn't have this
                keywords=_j(row[19] if n > 19 else "", []), # old keywords column
                rounds=0,                                    # old didn't have this
                insufficiency_type=row[12] if n > 12 else "",
                insight=row[15] if n > 15 else "",          # old lesson
                fix=row[16] if n > 16 else "",              # old corrected_behavior
                user_id=row[9] if n > 9 else "",
                session_id=row[8] if n > 8 else "",
                created_at=_as_float(row[10] if n > 10 else 0.0),
            )
        # New format
        return cls(
            id=row[0],
            question=row[1] if n > 1 else "",
            route=row[2] if n > 2 else "",
            sub_questions=json.loads(row[3]) if n > 3 and row[3] else [],
            keywords=json.loads(row[4]) if n > 4 and row[4] else [],
            rounds=int(row[5]) if n > 5 and row[5] else 0,
            insufficiency_type=row[6] if n > 6 else "",
            insight=row[7] if n > 7 else "",
            fix=row[8] if n > 8 else "",
            user_id=row[9] if n > 9 else "",
            session_id=row[10] if n > 10 else "",
            created_at=_as_float(row[11] if n > 11 else 0.0),
        )

    def _search_text(self) -> str:
        """Build the searchable text for vector embedding.

        question + keywords + insight + fix — the fields that help
        match a new question to relevant past experience.
        """
        parts = [self.question]
        if self.keywords:
            parts.extend(self.keywords)
        if self.insight:
            parts.append(self.insight)
        if self.fix:
            parts.append(self.fix)
        return " ".join(parts)


# ── EpisodicMemory ──────────────────────────────────────────────────────────

class EpisodicMemory:
    """跨 session 的情景记忆 — 记录经验、语义召回。

    SQLite: 完整结构化数据 (episodes 表)
    ChromaDB: 向量索引 (question + keywords + insight + fix)
    """

    COLLECTION_NAME = "episodes"

    def __init__(
        self,
        storage_dir: str = "",
        ttl_days: int = 180,
        purge_interval_hours: int = 24,
        embedding_model_path: str = "",
        enable_chroma: bool = True,
    ):
        if storage_dir:
            persist_dir = Path(storage_dir)
        else:
            persist_dir = Path(__file__).resolve().parent.parent.parent / "data"
        persist_dir.mkdir(parents=True, exist_ok=True)

        # ── Retention ──
        # 0 = keep forever; otherwise episodes older than ttl_days are
        # hidden from recall immediately and physically purged lazily.
        self._ttl_days = max(0, int(ttl_days))
        self._purge_interval = max(0.0, float(purge_interval_hours)) * 3600
        self._last_purge = 0.0

        # ── SQLite ──
        self._db_path = str(persist_dir / "episodes.db")
        self._init_sqlite()

        # ── ChromaDB ──
        self._chroma_dir = str(persist_dir / "chroma")
        self._ef = None   # lazy init via _ensure_chroma
        self._collection = None
        self._client = None
        self._embedding_model_path = embedding_model_path or ""
        self._enable_chroma = enable_chroma
        self._chroma_status = "disabled" if not enable_chroma else "not_initialized"
        self._chroma_retry_after = 0.0

        logger.info(
            "EpisodicMemory: ttl=%s, purge_interval=%sh, chroma=%s, model=%s",
            f"{self._ttl_days}d" if self._ttl_days else "off",
            purge_interval_hours,
            "enabled" if enable_chroma else "disabled",
            self._resolve_model_source(),
        )

    # ── SQLite ──────────────────────────────────────────────────────────

    def _init_sqlite(self):
        with sqlite_connect(self._db_path) as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS episodes (
                    id TEXT PRIMARY KEY,
                    question TEXT NOT NULL,
                    route TEXT DEFAULT '',
                    sub_questions_json TEXT DEFAULT '[]',
                    keywords_json TEXT DEFAULT '[]',
                    rounds INTEGER DEFAULT 0,
                    insufficiency_type TEXT DEFAULT '',
                    insight TEXT DEFAULT '',
                    fix TEXT DEFAULT '',
                    user_id TEXT DEFAULT '',
                    session_id TEXT DEFAULT '',
                    created_at REAL NOT NULL
                )
            """)
            # Migrations: add new columns to older DBs
            migrations = [
                "ALTER TABLE episodes ADD COLUMN question TEXT DEFAULT ''",
                "ALTER TABLE episodes ADD COLUMN route TEXT DEFAULT ''",
                "ALTER TABLE episodes ADD COLUMN sub_questions_json TEXT DEFAULT '[]'",
                "ALTER TABLE episodes ADD COLUMN keywords_json TEXT DEFAULT '[]'",
                "ALTER TABLE episodes ADD COLUMN rounds INTEGER DEFAULT 0",
                "ALTER TABLE episodes ADD COLUMN insufficiency_type TEXT DEFAULT ''",
                "ALTER TABLE episodes ADD COLUMN insight TEXT DEFAULT ''",
                "ALTER TABLE episodes ADD COLUMN fix TEXT DEFAULT ''",
                "ALTER TABLE episodes ADD COLUMN user_id TEXT DEFAULT ''",
                "ALTER TABLE episodes ADD COLUMN session_id TEXT DEFAULT ''",
            ]
            for m in migrations:
                try:
                    conn.execute(m)
                except sqlite3.OperationalError:
                    pass  # column already exists
            conn.execute("CREATE INDEX IF NOT EXISTS idx_ep_route ON episodes(route)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_ep_user ON episodes(user_id)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_ep_created ON episodes(created_at)")
            conn.commit()

    # ── ChromaDB (lazy init, best-effort) ────────────────────────────────

    def _resolve_model_source(self) -> str:
        """Resolve the embedding model to an absolute local path when possible.

        Relative paths are anchored at the project root so starting the
        process from another cwd does not silently disable Chroma. A value
        that is not a local directory is returned untouched (HF model ID).
        """
        src = (
            self._embedding_model_path
            or os.environ.get("EMBEDDING_MODEL_PATH")
            or os.environ.get("BGE_M3_MODEL_PATH")
            or "Qwen/Qwen3-Embedding-0.6B"
        )
        p = Path(src).expanduser()
        if not p.is_absolute():
            p = PROJECT_ROOT / p
        return str(p) if p.is_dir() else src

    @staticmethod
    def _is_local_model(src: str) -> bool:
        try:
            return Path(src).is_dir()
        except OSError:
            return False

    def _cutoff(self) -> float:
        """Timestamp before which an episode is expired. 0 = no expiry."""
        if self._ttl_days <= 0:
            return 0.0
        return time.time() - self._ttl_days * 86400

    def _is_expired(self, ep: "Episode", cutoff: float | None = None) -> bool:
        if cutoff is None:
            cutoff = self._cutoff()
        return bool(cutoff) and (not ep.created_at or ep.created_at < cutoff)

    def _ensure_chroma(self, force: bool = False):
        """Initialize ChromaDB collection. Fails gracefully if model unavailable.

        Sets self._collection = False on failure — SQLite still works.
        A failed attempt is retried after a backoff (see record/recall), so a
        long-running process can recover if the model/env becomes available.
        """
        if not self._enable_chroma:
            self._chroma_status = "disabled"
            self._collection = False
            return
        if self._collection is not None and self._collection is not False:
            return
        if self._collection is False and not force:
            if time.time() < self._chroma_retry_after:
                return
            # Backoff elapsed — allow another attempt.
            self._collection = None

        # Quick pre-check: if the embedding model source is a HF model ID
        # (not a local path) and no HF_ENDPOINT mirror is set, skip ChromaDB
        # to avoid hanging on model download.
        model_src = self._resolve_model_source()
        if not self._is_local_model(model_src) and "/" in model_src:
            if not os.environ.get("HF_ENDPOINT"):
                self._chroma_status = "skipped: no local embedding model and no HF_ENDPOINT"
                self._collection = False
                self._chroma_retry_after = time.time() + 600
                logger.info(
                    "EpisodicMemory: no local embedding model found at '%s' and no "
                    "HF_ENDPOINT set. Skipping ChromaDB (SQLite-only mode). Set "
                    "BGE_M3_MODEL_PATH to a local model directory to enable "
                    "semantic episode search.",
                    model_src,
                )
                return

        try:
            from src.chroma_client import make_client
            self._client = make_client(self._chroma_dir)
            try:
                self._collection = self._client.get_collection(
                    name=self.COLLECTION_NAME,
                    embedding_function=self._get_ef(),
                )
                logger.info("EpisodicMemory: ChromaDB collection '%s' loaded (%d episodes)",
                            self.COLLECTION_NAME, self._collection.count())
            except Exception:
                self._collection = self._client.create_collection(
                    name=self.COLLECTION_NAME,
                    embedding_function=self._get_ef(),
                    metadata={"hnsw:space": "cosine"},
                )
                logger.info("EpisodicMemory: created ChromaDB collection '%s'", self.COLLECTION_NAME)
            self._chroma_status = "ready"
        except Exception as e:
            self._chroma_status = f"unavailable: {e}"
            self._collection = False
            self._chroma_retry_after = time.time() + 600
            logger.warning("EpisodicMemory: ChromaDB unavailable (%s). SQLite-only mode.", e)

    def _get_ef(self):
        if self._ef is not None:
            return self._ef
        # Reuse the same embedding function pattern as DocumentVectorStore
        from chromadb.api.types import EmbeddingFunction, Documents, Embeddings
        model_source = self._resolve_model_source()

        class _EpisodeEF(EmbeddingFunction):
            def __init__(self2):
                self2._model_source = model_source
                self2._model = None
                self2._lock = None

            def _ensure(self2):
                if self2._model is not None:
                    return
                import threading
                if self2._lock is None:
                    self2._lock = threading.Lock()
                with self2._lock:
                    if self2._model is not None:
                        return
                    from sentence_transformers import SentenceTransformer
                    logger.info("EpisodicMemory: loading embedding model '%s'...", self2._model_source)
                    self2._model = SentenceTransformer(self2._model_source)
                    logger.info("EpisodicMemory: embedding model ready, dim=%d",
                                self2._model.get_sentence_embedding_dimension())

            def __call__(self2, input: Documents) -> Embeddings:
                self2._ensure()
                return self2._model.encode(
                    input, normalize_embeddings=True, show_progress_bar=False,
                ).tolist()

        self._ef = _EpisodeEF()
        return self._ef

    # ── Public API ──────────────────────────────────────────────────────

    def record(self, episode_dict: dict, session_id: str = "",
               user_id: str = "") -> str:
        """Record a new episode. Returns the episode ID.

        Args:
            episode_dict: {
                "question": "...",
                "route": "reasoning",
                "sub_questions": [...],
                "keywords": [...],
                "rounds": 1,
                "insufficiency_type": "" | "plan" | "knowledge" | "reasoning",
                "insight": "缺少反例说明",
                "fix": "搜索 2NF 部分依赖 反例",
            }
            session_id: Optional session.
            user_id: Optional user identifier.
        """
        ep = Episode(
            id=str(uuid.uuid4())[:12],
            question=episode_dict.get("question", ""),
            route=episode_dict.get("route", ""),
            sub_questions=episode_dict.get("sub_questions", []),
            keywords=episode_dict.get("keywords", []),
            rounds=episode_dict.get("rounds", 0),
            insufficiency_type=episode_dict.get("insufficiency_type", ""),
            insight=episode_dict.get("insight", ""),
            fix=episode_dict.get("fix", ""),
            user_id=user_id,
            session_id=session_id,
            created_at=time.time(),
        )

        # 1) SQLite
        with sqlite_connect(self._db_path) as conn:
            conn.execute(
                """INSERT OR REPLACE INTO episodes
                   (id, question, route, sub_questions_json, keywords_json,
                    rounds, insufficiency_type, insight, fix,
                    user_id, session_id, created_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    ep.id, ep.question, ep.route,
                    json.dumps(ep.sub_questions, ensure_ascii=False),
                    json.dumps(ep.keywords, ensure_ascii=False),
                    ep.rounds, ep.insufficiency_type, ep.insight, ep.fix,
                    ep.user_id, ep.session_id, ep.created_at,
                ),
            )
            conn.commit()

        # 2) Expire old experiences at most once per purge interval.
        #    Done before the vector write so a purge cannot race the new row.
        self._maybe_purge()

        # 3) ChromaDB (best-effort)
        try:
            self._ensure_chroma()
            if self._collection is not None and self._collection is not False:
                search_text = ep._search_text()
                self._collection.add(
                    ids=[ep.id],
                    documents=[search_text],
                    metadatas=[{
                        "question": ep.question[:200],
                        "route": ep.route,
                        "user_id": user_id,
                        "insufficiency_type": ep.insufficiency_type,
                        # Numeric timestamp lets future versions filter in Chroma;
                        # recall still post-filters so legacy rows without this
                        # key remain compatible.
                        "created_at": ep.created_at,
                    }],
                )
        except Exception as e:
            logger.warning("EpisodicMemory: ChromaDB upsert failed (SQLite OK): %s", e)

        logger.info("EpisodicMemory: recorded episode '%s' — '%s'",
                     ep.id, ep.question[:60])
        return ep.id

    def recall(self, query: str, top_k: int = 5,
               user_id: str = "") -> list[Episode]:
        """Semantic recall of relevant past episodes.

        Searches ChromaDB for episodes similar to the query,
        then loads full data from SQLite.

        Args:
            query: Natural language query (e.g. "RAG检索优化").
            top_k: Max episodes to return.
            user_id: Optional user filter — only returns this user's episodes.
                     Empty string = no filter (backward compatible).

        Returns:
            List of Episode objects, most relevant first.
        """
        try:
            self._maybe_purge()
            self._ensure_chroma()
            if self._collection is None or self._collection is False:
                return []  # ChromaDB unavailable, no semantic recall

            where_filter = None
            if user_id:
                where_filter = {"user_id": user_id}

            # Over-fetch: expired rows (and legacy rows missing the numeric
            # created_at metadata) are dropped in Python below, so ask for
            # more candidates than we intend to return.
            try:
                available = self._collection.count()
            except Exception:
                available = top_k * 4
            if available <= 0:
                return []
            n_results = min(max(top_k * 4, top_k), available)

            results = self._collection.query(
                query_texts=[query],
                n_results=n_results,
                where=where_filter,
                include=["metadatas", "distances"],
            )
            ids = results.get("ids", [[]])[0]
            if not ids:
                logger.debug("EpisodicMemory: no episodes found for '%s'", query[:60])
                return []

            cutoff = self._cutoff()
            episodes: list[Episode] = []
            skipped = 0
            with sqlite_connect(self._db_path) as conn:
                for ep_id in ids:
                    row = conn.execute(
                        "SELECT * FROM episodes WHERE id = ?", (ep_id,),
                    ).fetchone()
                    if not row:
                        continue
                    ep = Episode.from_row(row)
                    if self._is_expired(ep, cutoff):
                        skipped += 1
                        continue
                    episodes.append(ep)
                    if len(episodes) >= top_k:
                        break

            logger.info(
                "EpisodicMemory: recalled %d episodes for '%s'%s",
                len(episodes), query[:60],
                f" ({skipped} expired skipped)" if skipped else "",
            )
            return episodes
        except Exception as e:
            logger.warning("EpisodicMemory: recall failed: %s", e)
            return []

    # ── Retention ───────────────────────────────────────────────────────

    def _maybe_purge(self) -> int:
        """Purge at most once per configured interval. Never raises."""
        try:
            return self.purge_expired()
        except Exception as e:
            logger.warning("EpisodicMemory: lazy purge failed: %s", e)
            return 0

    def purge_expired(self, force: bool = False) -> int:
        """Delete episodes older than the TTL from SQLite and Chroma.

        Args:
            force: ignore the purge interval (manual maintenance calls).

        Returns:
            Number of episodes removed.
        """
        if self._ttl_days <= 0:
            return 0
        now = time.time()
        if (not force and self._purge_interval > 0
                and now - self._last_purge < self._purge_interval):
            return 0
        self._last_purge = now
        cutoff = now - self._ttl_days * 86400

        with sqlite_connect(self._db_path) as conn:
            ids = [
                r[0] for r in conn.execute(
                    "SELECT id FROM episodes "
                    "WHERE created_at IS NULL OR CAST(created_at AS REAL) < ?",
                    (cutoff,),
                ).fetchall()
            ]

        if not ids:
            logger.debug("EpisodicMemory: no expired episodes (ttl=%dd)", self._ttl_days)
            return 0

        # Delete the vectors first. If that fails while Chroma is supposed to
        # be active, keep the SQLite rows too: deleting only one side would
        # leave orphan vectors that keep occupying recall candidates.
        try:
            self._ensure_chroma()
            if self._collection is not None and self._collection is not False:
                self._collection.delete(ids=ids)
        except Exception as e:
            logger.warning(
                "EpisodicMemory: Chroma delete failed; keeping %d expired rows "
                "for the next purge: %s", len(ids), e,
            )
            return 0

        with sqlite_connect(self._db_path) as conn:
            conn.executemany(
                "DELETE FROM episodes WHERE id = ?", [(i,) for i in ids],
            )
            conn.commit()

        logger.info(
            "EpisodicMemory: purged %d expired episodes (ttl=%dd)",
            len(ids), self._ttl_days,
        )
        return len(ids)

    def get(self, episode_id: str) -> Episode | None:
        """Retrieve a single episode by ID."""
        with sqlite_connect(self._db_path) as conn:
            row = conn.execute(
                "SELECT * FROM episodes WHERE id = ?", (episode_id,),
            ).fetchone()
            if row:
                return Episode.from_row(row)
        return None

    def update(self, episode_id: str, **fields):
        """Update specific fields of an existing episode. SQLite-only (ChromaDB is append-only).

        Supported fields: insight, fix, insufficiency_type, rounds, keywords.
        """
        allowed = {"insight", "fix", "insufficiency_type", "rounds", "keywords"}
        updates = {k: v for k, v in fields.items() if k in allowed}
        if not updates:
            return

        set_clauses = []
        params: list = []
        for k, v in updates.items():
            if k == "keywords":
                set_clauses.append("keywords_json = ?")
                params.append(json.dumps(v, ensure_ascii=False))
            else:
                set_clauses.append(f"{k} = ?")
                params.append(v)
        params.append(episode_id)

        with sqlite_connect(self._db_path) as conn:
            conn.execute(
                f"UPDATE episodes SET {', '.join(set_clauses)} WHERE id = ?",
                params,
            )
            conn.commit()
        logger.info("EpisodicMemory: updated episode '%s' — %s", episode_id, list(updates.keys()))

    def list(self, route: str = "", user_id: str = "",
             limit: int = 20) -> list[Episode]:
        """List recent, non-expired episodes, optionally filtered by route/user."""
        with sqlite_connect(self._db_path) as conn:
            conditions = []
            params: list = []
            if route:
                conditions.append("route = ?")
                params.append(route)
            if user_id:
                conditions.append("user_id = ?")
                params.append(user_id)
            cutoff = self._cutoff()
            if cutoff:
                conditions.append("created_at IS NOT NULL AND CAST(created_at AS REAL) >= ?")
                params.append(cutoff)
            where = ("WHERE " + " AND ".join(conditions)) if conditions else ""
            params.append(limit)
            rows = conn.execute(
                f"SELECT * FROM episodes {where} ORDER BY created_at DESC LIMIT ?",
                params,
            ).fetchall()
        return [Episode.from_row(r) for r in rows]

    def delete(self, episode_id: str):
        """Delete an episode from both stores."""
        with sqlite_connect(self._db_path) as conn:
            conn.execute("DELETE FROM episodes WHERE id = ?", (episode_id,))
            conn.commit()
        try:
            self._ensure_chroma()
            if self._collection is not None and self._collection is not False:
                self._collection.delete(ids=[episode_id])
        except Exception as e:
            logger.warning("EpisodicMemory: ChromaDB delete failed for '%s': %s", episode_id, e)
        logger.info("EpisodicMemory: deleted episode '%s'", episode_id)

    def stats(self) -> dict:
        """Get episode count, route distribution, and retention status."""
        with sqlite_connect(self._db_path) as conn:
            total = conn.execute("SELECT COUNT(*) FROM episodes").fetchone()[0]
            routes = conn.execute(
                "SELECT route, COUNT(*) FROM episodes GROUP BY route"
            ).fetchall()
            cutoff = self._cutoff()
            expired = 0
            if cutoff:
                expired = conn.execute(
                    "SELECT COUNT(*) FROM episodes "
                    "WHERE created_at IS NULL OR CAST(created_at AS REAL) < ?",
                    (cutoff,),
                ).fetchone()[0]
        return {
            "total_episodes": total,
            "by_route": {r[0] or "(none)": r[1] for r in routes},
            "ttl_days": self._ttl_days,
            "expired_pending_purge": expired,
            "chroma": self._chroma_status,
        }
