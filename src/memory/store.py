# Memory Store — SQLite-backed session memory, search cache, and plan cache
#
# Pure SQLite storage. No vector / semantic caching — that lives in src/cache/.
#
# Tables:
#   session_messages — conversation history (short-term memory)
#   search_cache     — exact-match search result cache (episodic memory)
#   plan_cache       — exact-match planner output cache (episodic memory)
#   sessions         — session metadata

from __future__ import annotations

import hashlib
import json
import logging
import sqlite3
import time
from pathlib import Path
from typing import Optional

from src.sqlite_utils import connect as sqlite_connect

logger = logging.getLogger(__name__)


def _hash_query(query: str) -> str:
    return hashlib.sha256(query.strip().lower().encode()).hexdigest()[:16]


class MemoryStore:
    """SQLite 记忆存储 — 纯精确匹配，无语义搜索。

    SQLite: 精确匹配缓存（查询哈希 → 搜索结果 / 规划）
    语义缓存: 已迁移到 src/cache/semantic_cache.py (Qdrant)
    """

    def __init__(self, db_path: str = ""):
        if db_path:
            p = Path(db_path)
            if p.is_dir() or p.suffix == "":
                p = p / "memory.db"
            p.parent.mkdir(parents=True, exist_ok=True)
            self._db_path = str(p)
        else:
            default_dir = Path(__file__).resolve().parent.parent.parent / "data"
            default_dir.mkdir(parents=True, exist_ok=True)
            self._db_path = str(default_dir / "memory.db")
        self._init_sqlite()

    # ==================================================================
    # SQLite
    # ==================================================================
    def _init_sqlite(self):
        with sqlite_connect(self._db_path) as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS search_cache (
                    query_hash TEXT PRIMARY KEY,
                    query_text TEXT NOT NULL,
                    results_json TEXT NOT NULL,
                    created_at REAL NOT NULL,
                    ttl_days INTEGER NOT NULL DEFAULT 7
                )
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS plan_cache (
                    topic_hash TEXT PRIMARY KEY,
                    topic TEXT NOT NULL,
                    plan_json TEXT NOT NULL,
                    background_json TEXT,
                    created_at REAL NOT NULL
                )
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS sessions (
                    session_id TEXT PRIMARY KEY,
                    topic TEXT NOT NULL,
                    plan_json TEXT,
                    report TEXT,
                    created_at REAL NOT NULL,
                    owner_id TEXT NOT NULL DEFAULT ''
                )
            """)
            conn.execute("CREATE INDEX IF NOT EXISTS idx_search_created ON search_cache(created_at)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_plan_created ON plan_cache(created_at)")
            conn.execute("""
                CREATE TABLE IF NOT EXISTS session_messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    created_at REAL NOT NULL,
                    FOREIGN KEY (session_id) REFERENCES sessions(session_id)
                )
            """)
            conn.execute("CREATE INDEX IF NOT EXISTS idx_msg_session ON session_messages(session_id)")
            # Migration: add updated_at column for older DBs
            try:
                conn.execute("ALTER TABLE sessions ADD COLUMN updated_at REAL")
            except sqlite3.OperationalError:
                pass
            # Migration: owner_id for tenant isolation (old rows stay '' and
            # become invisible until claimed by a migration/admin action).
            try:
                conn.execute(
                    "ALTER TABLE sessions ADD COLUMN owner_id TEXT NOT NULL DEFAULT ''"
                )
            except sqlite3.OperationalError:
                pass
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_sessions_owner "
                "ON sessions(owner_id)"
            )
            conn.commit()

    # ==================================================================
    # Search Cache (exact match only)
    # ==================================================================
    def cache_search_result(self, query: str, results: list, answer: str = ""):
        """Cache search result by exact query hash (SQLite only)."""
        query_hash = _hash_query(query)
        payload = {
            "results": [{"title": r.title, "url": r.url, "content": r.content, "score": r.score} for r in results],
            "answer": answer,
        }
        now = time.time()

        with sqlite_connect(self._db_path) as conn:
            conn.execute(
                "INSERT OR REPLACE INTO search_cache(query_hash, query_text, results_json, created_at) VALUES(?, ?, ?, ?)",
                (query_hash, query, json.dumps(payload, ensure_ascii=False), now),
            )
            conn.commit()

    def get_cached_search(self, query: str) -> Optional[tuple[list, str]]:
        """Look up cached search result by exact query hash."""
        query_hash = _hash_query(query)
        now = time.time()

        with sqlite_connect(self._db_path) as conn:
            row = conn.execute(
                "SELECT results_json, created_at, ttl_days FROM search_cache WHERE query_hash = ?",
                (query_hash,),
            ).fetchone()
            if row:
                results_json, created_at, ttl_days = row
                if now - created_at < ttl_days * 86400:
                    payload = json.loads(results_json)
                    results = []
                    for r in payload.get("results", []):
                        from ..memory.schemas import SearchResult
                        results.append(SearchResult(**r))
                    logger.info("search cache HIT (exact): %s", query[:50])
                    return results, payload.get("answer", "")

        return None

    # ==================================================================
    # Plan Cache (exact match only)
    # ==================================================================
    def cache_plan(self, topic: str, plan: list[dict], background: str = ""):
        """Cache planner output by exact topic hash (SQLite only)."""
        topic_hash = _hash_query(topic)
        now = time.time()

        with sqlite_connect(self._db_path) as conn:
            conn.execute(
                "INSERT OR REPLACE INTO plan_cache(topic_hash, topic, plan_json, background_json, created_at) VALUES(?, ?, ?, ?, ?)",
                (topic_hash, topic, json.dumps(plan, ensure_ascii=False), json.dumps({"bg": background}, ensure_ascii=False), now),
            )
            conn.commit()

    def get_cached_plan(self, topic: str) -> Optional[tuple[list[dict], str]]:
        """Look up cached plan by exact topic hash. Returns (plan_items, background) or None."""
        topic_hash = _hash_query(topic)

        with sqlite_connect(self._db_path) as conn:
            row = conn.execute(
                "SELECT plan_json, background_json FROM plan_cache WHERE topic_hash = ?",
                (topic_hash,),
            ).fetchone()
            if row:
                plan = json.loads(row[0])
                bg = json.loads(row[1]).get("bg", "")
                logger.info("plan cache HIT (exact): %s", topic[:50])
                return plan, bg

        return None

    # ==================================================================
    # Session
    # ==================================================================
    def save_session(
        self,
        session_id: str,
        topic: str,
        plan: list[dict] | None = None,
        report: str = "",
        owner_id: str = "",
    ):
        with sqlite_connect(self._db_path) as conn:
            conn.execute(
                "INSERT INTO sessions"
                "(session_id, topic, plan_json, report, created_at, updated_at, owner_id) "
                "VALUES(?, ?, ?, ?, ?, ?, ?) "
                "ON CONFLICT(session_id) DO UPDATE SET "
                "topic=excluded.topic, plan_json=excluded.plan_json, "
                "report=excluded.report, updated_at=excluded.updated_at",
                (
                    session_id,
                    topic,
                    json.dumps(plan, ensure_ascii=False) if plan else None,
                    report,
                    time.time(),
                    time.time(),
                    owner_id,
                ),
            )
            conn.commit()

    def ensure_session(self, session_id: str, owner_id: str, topic: str = "") -> bool:
        """Create the session if missing; claim legacy rows for ``owner_id``.

        Returns True when a new row was created. Raises PermissionError when
        the session already belongs to a different owner.
        """
        if not owner_id:
            raise ValueError("owner_id is required")
        with sqlite_connect(self._db_path) as conn:
            row = conn.execute(
                "SELECT owner_id FROM sessions WHERE session_id = ?",
                (session_id,),
            ).fetchone()
            now = time.time()
            if row is None:
                conn.execute(
                    "INSERT INTO sessions"
                    "(session_id, topic, plan_json, report, created_at, updated_at, owner_id) "
                    "VALUES(?, ?, NULL, '', ?, ?, ?)",
                    (session_id, topic, now, now, owner_id),
                )
                conn.commit()
                return True
            existing = row[0] or ""
            if existing and existing != owner_id:
                raise PermissionError("Session belongs to another user")
            if not existing:
                conn.execute(
                    "UPDATE sessions SET owner_id = ? WHERE session_id = ?",
                    (owner_id, session_id),
                )
                conn.commit()
        return False

    def session_owner(self, session_id: str) -> str:
        with sqlite_connect(self._db_path) as conn:
            row = conn.execute(
                "SELECT owner_id FROM sessions WHERE session_id = ?",
                (session_id,),
            ).fetchone()
        return (row[0] or "") if row else ""

    def get_session(self, session_id: str, owner_id: str = "") -> Optional[dict]:
        sql = "SELECT topic, plan_json, report FROM sessions WHERE session_id = ?"
        params: list = [session_id]
        if owner_id:
            sql += " AND owner_id = ?"
            params.append(owner_id)
        with sqlite_connect(self._db_path) as conn:
            row = conn.execute(sql, params).fetchone()
            if row:
                return {
                    "topic": row[0],
                    "plan": json.loads(row[1]) if row[1] else None,
                    "report": row[2],
                }
        return None

    def delete_session(self, session_id: str, owner_id: str = "") -> bool:
        """Delete a session and its chat messages.

        With ``owner_id`` the delete only happens when the session belongs
        to that owner; returns False when it did not match.
        """
        with sqlite_connect(self._db_path) as conn:
            if owner_id:
                row = conn.execute(
                    "SELECT 1 FROM sessions WHERE session_id = ? AND owner_id = ?",
                    (session_id, owner_id),
                ).fetchone()
                if row is None:
                    return False
            conn.execute("DELETE FROM session_messages WHERE session_id = ?", (session_id,))
            conn.execute("DELETE FROM sessions WHERE session_id = ?", (session_id,))
            conn.commit()
        return True

    def list_sessions(self, owner_id: str = "") -> list[dict]:
        """List saved sessions ordered by updated_at descending.

        ``owner_id`` is mandatory at the API boundary; the empty default is
        kept only for old scripts/tests and is never used by a router.
        """
        sql = (
            "SELECT session_id, topic, created_at, updated_at, report "
            "FROM sessions"
        )
        params: list = []
        if owner_id:
            sql += " WHERE owner_id = ?"
            params.append(owner_id)
        sql += " ORDER BY COALESCE(updated_at, created_at) DESC"
        with sqlite_connect(self._db_path) as conn:
            try:
                rows = conn.execute(sql, params).fetchall()
            except sqlite3.OperationalError:
                conn.execute("ALTER TABLE sessions ADD COLUMN updated_at REAL")
                conn.commit()
                rows = conn.execute(sql, params).fetchall()
        return [
            {
                "session_id": row[0],
                "topic": row[1],
                "created_at": row[2],
                "updated_at": row[3],
                "report_preview": (row[4] or "")[:200],
            }
            for row in rows
        ]

    def add_chat_message(self, session_id: str, role: str, content: str):
        """Add a chat message to a session and bump updated_at."""
        now = time.time()
        with sqlite_connect(self._db_path) as conn:
            conn.execute(
                "INSERT INTO session_messages(session_id, role, content, created_at) VALUES(?, ?, ?, ?)",
                (session_id, role, content, now),
            )
            conn.execute(
                "UPDATE sessions SET updated_at = ? WHERE session_id = ?",
                (now, session_id),
            )
            conn.commit()

    def delete_last_message(self, session_id: str, role: str | None = None) -> bool:
        """Delete the most recent message (optionally of one role).

        Used by the chat layer to roll back the optimistic user message when
        a request pauses for confirmation instead of producing an answer.
        """
        where = "session_id = ?"
        params: list = [session_id]
        if role:
            where += " AND role = ?"
            params.append(role)
        with sqlite_connect(self._db_path) as conn:
            row = conn.execute(
                f"SELECT id FROM session_messages WHERE {where} "
                "ORDER BY created_at DESC, id DESC LIMIT 1",
                params,
            ).fetchone()
            if not row:
                return False
            conn.execute("DELETE FROM session_messages WHERE id = ?", (row[0],))
            conn.commit()
        return True

    def get_chat_history(self, session_id: str,
                         owner_id: str = "") -> list[dict]:
        """Get chat history for a session ordered by time.

        With ``owner_id`` set, a session belonging to somebody else reads as
        empty rather than raising — callers treat both the same way.
        """
        with sqlite_connect(self._db_path) as conn:
            if owner_id:
                owned = conn.execute(
                    "SELECT 1 FROM sessions WHERE session_id = ? AND owner_id = ?",
                    (session_id, owner_id),
                ).fetchone()
                if not owned:
                    return []
            rows = conn.execute(
                "SELECT role, content, created_at FROM session_messages WHERE session_id = ? ORDER BY created_at ASC",
                (session_id,),
            ).fetchall()
        return [{"role": row[0], "content": row[1], "created_at": row[2]} for row in rows]
