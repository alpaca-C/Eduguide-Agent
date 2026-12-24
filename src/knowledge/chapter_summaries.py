# Per-chapter summaries: storage, cache digest and lookup helpers.
#
# A chapter summary is derived data: it is regenerated when the chapter's
# chunk set or the LLM model changes.  It is kept in its own SQLite file
# instead of ChromaDB on purpose — synthetic summary chunks would enter
# concept extraction, change chunk counts and skew the graph.

from __future__ import annotations

import hashlib
import json
import logging
import sqlite3
import time
from contextlib import contextmanager
from pathlib import Path

from src.sqlite_utils import connect as sqlite_connect

logger = logging.getLogger(__name__)

DEFAULT_DB_PATH = Path(__file__).resolve().parents[2] / "data" / "chapter_summaries.db"

_SCHEMA = """
CREATE TABLE IF NOT EXISTS chapter_summary (
    owner_id      TEXT NOT NULL DEFAULT '',
    doc_filename  TEXT NOT NULL,
    chapter_title TEXT NOT NULL,
    summary_json  TEXT NOT NULL,
    chunk_digest  TEXT NOT NULL,
    model         TEXT NOT NULL DEFAULT '',
    updated_at    REAL NOT NULL,
    PRIMARY KEY (owner_id, doc_filename, chapter_title)
)
"""


def _text_hash(text: str) -> str:
    return hashlib.sha1((text or "").encode("utf-8", errors="replace")).hexdigest()[:16]


def chapter_digest(chunks: list[dict], model: str = "") -> str:
    """Stable fingerprint of a chapter's content + the model that summarized it.

    Sorting makes the digest independent of collection order; changing one
    chunk's text, adding a chunk or switching models all invalidate the cache.
    """
    parts = sorted(
        f"{c.get('chunk_id', '')}:{_text_hash(c.get('text', ''))}" for c in chunks
    )
    payload = "|".join(parts) + "||" + (model or "")
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()


class ChapterSummaryStore:
    """SQLite-backed cache of chapter summaries."""

    def __init__(self, db_path: str | Path | None = None):
        self._path = Path(db_path) if db_path else DEFAULT_DB_PATH
        self._path.parent.mkdir(parents=True, exist_ok=True)
        # Workers start together; serializing the migration prevents two
        # processes from both trying to rename the old table.
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            self._migrate(conn)
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _connect(self) -> sqlite3.Connection:
        return sqlite_connect(self._path)

    @contextmanager
    def _cursor(self):
        conn = self._connect()
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    @staticmethod
    def _migrate(conn: sqlite3.Connection) -> None:
        """Create the table, or upgrade a pre-isolation one to owner scoping.

        The old primary key was ``(doc_filename, chapter_title)``; that cannot
        be changed with ALTER, so the table is rebuilt once.  Existing rows
        become ``owner_id = ''`` (legacy/unscoped), the same convention the
        other stores use.
        """
        cols = {
            row[1] for row in conn.execute("PRAGMA table_info(chapter_summary)")
        }
        if cols and "owner_id" not in cols:
            conn.execute(
                "ALTER TABLE chapter_summary RENAME TO chapter_summary_pre_owner"
            )
            conn.execute(_SCHEMA)
            conn.execute(
                "INSERT INTO chapter_summary "
                "(owner_id, doc_filename, chapter_title, summary_json, "
                " chunk_digest, model, updated_at) "
                "SELECT '', doc_filename, chapter_title, summary_json, "
                "       chunk_digest, model, updated_at "
                "FROM chapter_summary_pre_owner"
            )
            conn.execute("DROP TABLE chapter_summary_pre_owner")
            logger.info("[chapter-summaries] migrated table to owner scoping")
            return
        conn.execute(_SCHEMA)

    def get(self, doc_filename: str, chapter_title: str,
            owner_id: str = "") -> dict | None:
        with self._cursor() as conn:
            row = conn.execute(
                "SELECT summary_json, chunk_digest, model, updated_at "
                "FROM chapter_summary "
                "WHERE owner_id = ? AND doc_filename = ? AND chapter_title = ?",
                (owner_id, doc_filename, chapter_title),
            ).fetchone()
        return self._row_to_dict(row, doc_filename, chapter_title)

    def put(self, doc_filename: str, chapter_title: str, summary: dict,
            digest: str, model: str = "", owner_id: str = "") -> None:
        payload = json.dumps(summary, ensure_ascii=False)
        with self._cursor() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO chapter_summary "
                "(owner_id, doc_filename, chapter_title, summary_json, "
                " chunk_digest, model, updated_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (owner_id, doc_filename, chapter_title, payload, digest,
                 model, time.time()),
            )

    def list_for_doc(self, doc_filename: str, owner_id: str = "") -> list[dict]:
        with self._cursor() as conn:
            rows = conn.execute(
                "SELECT summary_json, chunk_digest, model, updated_at, chapter_title "
                "FROM chapter_summary "
                "WHERE owner_id = ? AND doc_filename = ? ORDER BY updated_at",
                (owner_id, doc_filename),
            ).fetchall()
        out = []
        for row in rows:
            item = self._row_to_dict(row[:4], doc_filename, row[4])
            if item:
                out.append(item)
        return out

    def delete_doc(self, doc_filename: str, owner_id: str = "") -> int:
        with self._cursor() as conn:
            cur = conn.execute(
                "DELETE FROM chapter_summary "
                "WHERE owner_id = ? AND doc_filename = ?",
                (owner_id, doc_filename),
            )
            return cur.rowcount or 0

    def clear(self, owner_id: str | None = None) -> int:
        """Delete summaries.  ``owner_id=None`` clears every owner (admin)."""
        with self._cursor() as conn:
            if owner_id is None:
                cur = conn.execute("DELETE FROM chapter_summary")
            else:
                cur = conn.execute(
                    "DELETE FROM chapter_summary WHERE owner_id = ?", (owner_id,)
                )
            return cur.rowcount or 0

    @staticmethod
    def _row_to_dict(row, doc_filename: str, chapter_title: str) -> dict | None:
        if not row:
            return None
        summary_json, digest, model, updated_at = row
        try:
            summary = json.loads(summary_json)
        except (TypeError, ValueError):
            return None
        return {
            "doc_filename": doc_filename,
            "chapter_title": chapter_title,
            **(summary if isinstance(summary, dict) else {}),
            "digest": digest,
            "model": model,
            "updated_at": updated_at,
        }


_default_store: ChapterSummaryStore | None = None


def get_store() -> ChapterSummaryStore:
    global _default_store
    if _default_store is None:
        _default_store = ChapterSummaryStore()
    return _default_store


def get_summary_map(doc_filename: str, owner_id: str = "") -> dict[str, dict]:
    """Cached summaries for one document, keyed by chapter title.

    Never raises: callers use it to decorate outlines and must not fail when
    the cache file is unavailable.
    """
    try:
        return {
            s["chapter_title"]: s
            for s in get_store().list_for_doc(doc_filename, owner_id=owner_id)
        }
    except Exception as e:  # pragma: no cover - defensive
        logger.warning("chapter summary cache unreadable: %s", e)
        return {}
