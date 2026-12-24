"""Shared dependencies and global state for all API routers.

All singletons are managed through src.context.AppContext — a single
centralized container that replaces the previously scattered module-level
globals. Routers can continue to import individual names (config, store,
kg, vs, etc.) without changes.
"""

from __future__ import annotations

import json
import logging
import sqlite3
import time
from pathlib import Path

from src.sqlite_utils import connect as sqlite_connect
from src.tenancy import tenant_key

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

logger = logging.getLogger(__name__)

# ── Boot AppContext at import time ─────────────────────────────────────

from src.context import init_context, get_context, AppContext

_ctx: AppContext = init_context()

# ── Re-export individual names for backward compat ─────────────────────

config         = _ctx.config
store          = _ctx.memory_store
kg             = _ctx.knowledge_graph
chapter_agent  = _ctx.chapter_agent
vs             = _ctx.vector_store
memory_manager = _ctx.memory_manager
working_attachments = _ctx.working_attachments
exact_cache    = _ctx.exact_cache
gssc_pipeline  = _ctx.gssc_pipeline
rag_skill      = _ctx.rag_skill
supervisor     = _ctx.supervisor  # may be None if init failed

chapters_cache: dict = _ctx.chapters_cache
uploaded_files: dict[str, str] = _ctx.uploaded_files

# ── Paths ──────────────────────────────────────────────────────────────

UPLOAD_DIR = PROJECT_ROOT / "uploads"
UPLOAD_DIR.mkdir(exist_ok=True)
CHAPTERS_DB = PROJECT_ROOT / "storage" / "memory.db"

# ── FastAPI dependency (for gradual migration) ─────────────────────────

def get_app_context() -> AppContext:
    """FastAPI Depends callable — returns the shared AppContext."""
    return get_context()


# ── Tenant (owner) helpers ─────────────────────────────────────────────
#
# owner_id comes from the authenticated user, never from the request body.
# ``tenant_key`` (src/tenancy.py) normalizes the dev/legacy owner to "" so
# pre-isolation data keeps working.  The helpers below additionally use an
# unambiguous "\x00" separator for the in-memory maps (owner ids are hex
# strings, so they cannot contain it).

def safe_filename(name: str) -> str:
    """Return a bare, safe filename or "" — blocks path traversal.

    Upload paths and deletion endpoints take a client-supplied name; joining
    it to a directory without this check would allow ``../../...``.
    """
    raw = (name or "").strip()
    if not raw or "/" in raw or "\\" in raw or "\x00" in raw:
        return ""
    base = Path(raw).name
    if base in (".", "..") or base != raw:
        return ""
    return base


def _owner_key(owner_id: str, filename: str) -> str:
    tid = tenant_key(owner_id)
    return f"{tid}\x00{filename}" if tid else filename


def upload_dir_for(owner_id: str, *, create: bool = True) -> Path:
    """Per-owner upload directory.

    The legacy/dev tenant keeps using the project-level ``uploads/`` so
    existing files and tests stay where they are.
    """
    tid = tenant_key(owner_id)
    directory = UPLOAD_DIR / tid if tid else UPLOAD_DIR
    if create:
        directory.mkdir(parents=True, exist_ok=True)
    return directory


def register_upload(owner_id: str, filename: str, path: str | Path) -> None:
    uploaded_files[_owner_key(owner_id, filename)] = str(path)


def uploaded_path(owner_id: str, filename: str) -> str:
    """Resolve an uploaded file for this owner, or "" when not theirs."""
    name = safe_filename(filename)
    if not name:
        return ""
    path = uploaded_files.get(_owner_key(owner_id, name))
    if path and Path(path).exists():
        return path
    candidate = upload_dir_for(owner_id, create=False) / name
    if candidate.is_file():
        uploaded_files[_owner_key(owner_id, name)] = str(candidate)
        return str(candidate)
    return ""


def remove_uploaded(owner_id: str, filename: str) -> str:
    """Remove the in-memory entry; returns the last known path (or "")."""
    name = safe_filename(filename)
    if not name:
        return ""
    return uploaded_files.pop(_owner_key(owner_id, name), "")


def list_uploaded(owner_id: str) -> list[str]:
    """Sync this owner's in-memory entries with disk and list their files."""
    tid = tenant_key(owner_id)
    prefix = f"{tid}\x00" if tid else None
    names: set[str] = set()

    for key, path in list(uploaded_files.items()):
        if prefix is not None:
            if not key.startswith(prefix):
                continue
            name = key[len(prefix):]
        else:
            if "\x00" in key:
                continue
            name = key
        if Path(path).exists():
            names.add(name)
        else:
            del uploaded_files[key]

    directory = upload_dir_for(owner_id, create=False)
    if directory.exists():
        for p in directory.iterdir():
            if p.is_file():
                names.add(p.name)
                uploaded_files[_owner_key(owner_id, p.name)] = str(p)
    return sorted(names)


# ── Chapter cache helpers ──────────────────────────────────────────────
#
# Detection results (page ranges + split mode + extracted text) are written by
# /chapters/detect and read by /knowledge/process.  With several uvicorn
# workers those two requests can land in different processes, so the
# in-process dict alone is not enough: it is an L1 cache in front of a SQLite
# table in the same database as ``doc_chapters``.

_CHAPTER_CACHE_SCHEMA = (
    "CREATE TABLE IF NOT EXISTS chapter_cache ("
    " owner_id TEXT NOT NULL DEFAULT '',"
    " label TEXT NOT NULL,"
    " info_json TEXT NOT NULL,"
    " updated_at REAL NOT NULL,"
    " PRIMARY KEY (owner_id, label))"
)

# Paths whose schema this process has already verified.  Creating the cache
# table on every read would take a write lock on every chapter lookup.
_SCHEMA_READY: set[str] = set()


def _cache_conn() -> sqlite3.Connection:
    return _get_chapters_conn()


def chapter_cache_key(owner_id: str, label: str) -> str:
    return _owner_key(owner_id, label)


def chapter_cache_get(owner_id: str, label: str) -> dict:
    key = chapter_cache_key(owner_id, label)
    cached = chapters_cache.get(key)
    if cached is not None:
        return cached
    try:
        conn = _cache_conn()
        row = conn.execute(
            "SELECT info_json FROM chapter_cache WHERE owner_id = ? AND label = ?",
            (tenant_key(owner_id), label),
        ).fetchone()
        conn.close()
    except Exception as e:
        logger.warning("chapter cache read failed: %s", e)
        return {}
    if not row:
        return {}
    try:
        info = json.loads(row[0])
    except (TypeError, ValueError):
        return {}
    chapters_cache[key] = info
    return info


def chapter_cache_put(owner_id: str, label: str, info: dict) -> None:
    key = chapter_cache_key(owner_id, label)
    chapters_cache[key] = info
    try:
        conn = _cache_conn()
        conn.execute(
            "INSERT OR REPLACE INTO chapter_cache "
            "(owner_id, label, info_json, updated_at) VALUES (?, ?, ?, ?)",
            (
                tenant_key(owner_id), label,
                json.dumps(info, ensure_ascii=False), time.time(),
            ),
        )
        conn.commit()
        conn.close()
    except Exception as e:
        # L1 still has the entry, so single-worker mode keeps working even if
        # the shared database is momentarily unavailable.
        logger.warning("chapter cache write failed: %s", e)


def chapter_cache_pop(owner_id: str, label: str) -> dict:
    info = chapters_cache.pop(chapter_cache_key(owner_id, label), {})
    try:
        conn = _cache_conn()
        if not info:
            row = conn.execute(
                "SELECT info_json FROM chapter_cache "
                "WHERE owner_id = ? AND label = ?",
                (tenant_key(owner_id), label),
            ).fetchone()
            if row:
                try:
                    info = json.loads(row[0])
                except (TypeError, ValueError):
                    info = {}
        conn.execute(
            "DELETE FROM chapter_cache WHERE owner_id = ? AND label = ?",
            (tenant_key(owner_id), label),
        )
        conn.commit()
        conn.close()
    except Exception as e:
        logger.warning("chapter cache delete failed: %s", e)
    return info


def chapter_cache_items(owner_id: str):
    """Yield ``(label, info)`` for one owner, stripping the internal prefix.

    The database is the cross-process source of truth; L1 overlays entries
    written since the last read (same process, not yet committed).
    """
    tid = tenant_key(owner_id)
    merged: dict[str, dict] = {}
    try:
        conn = _cache_conn()
        rows = conn.execute(
            "SELECT label, info_json FROM chapter_cache WHERE owner_id = ?",
            (tid,),
        ).fetchall()
        conn.close()
        for label, payload in rows:
            try:
                merged[label] = json.loads(payload)
            except (TypeError, ValueError):
                continue
    except Exception as e:
        logger.warning("chapter cache listing failed: %s", e)

    prefix = f"{tid}\x00" if tid else None
    for key, info in list(chapters_cache.items()):
        if prefix is not None:
            if not key.startswith(prefix):
                continue
            merged[key[len(prefix):]] = info
        elif "\x00" not in key:
            merged[key] = info
    return iter(merged.items())


def chapter_cache_clear(owner_id: str) -> None:
    for label, _info in list(chapter_cache_items(owner_id)):
        chapters_cache.pop(chapter_cache_key(owner_id, label), None)
    try:
        conn = _cache_conn()
        conn.execute(
            "DELETE FROM chapter_cache WHERE owner_id = ?",
            (tenant_key(owner_id),),
        )
        conn.commit()
        conn.close()
    except Exception as e:
        logger.warning("chapter cache clear failed: %s", e)


# ── Chapter DB helpers ─────────────────────────────────────────────────

_CHAPTERS_SCHEMA = (
    "CREATE TABLE IF NOT EXISTS doc_chapters ("
    " owner_id TEXT NOT NULL DEFAULT '',"
    " filename TEXT NOT NULL,"
    " chapters_json TEXT,"
    " updated_at REAL,"
    " PRIMARY KEY (owner_id, filename))"
)


def _get_chapters_conn() -> sqlite3.Connection:
    """Open the chapter database, creating/migrating it exactly once.

    Several workers may import this module at the same time.  The fast path
    (table already has ``owner_id``) takes no write lock; the slow path uses
    ``BEGIN IMMEDIATE`` so two processes cannot both rename the old table.
    """
    CHAPTERS_DB.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite_connect(CHAPTERS_DB)
    columns = {row[1] for row in conn.execute("PRAGMA table_info(doc_chapters)")}
    if "owner_id" in columns:
        path_key = str(CHAPTERS_DB)
        if path_key not in _SCHEMA_READY:
            conn.execute(_CHAPTER_CACHE_SCHEMA)
            conn.commit()
            _SCHEMA_READY.add(path_key)
        return conn

    conn.close()
    conn = sqlite_connect(CHAPTERS_DB, isolation_level=None)
    try:
        conn.execute("BEGIN IMMEDIATE")
        columns = {
            row[1] for row in conn.execute("PRAGMA table_info(doc_chapters)")
        }
        if columns and "owner_id" not in columns:
            # Pre-isolation table: filename alone was the primary key, so two
            # users could never store the same book. Rebuild instead of ALTER
            # because SQLite cannot change a primary key in place.
            conn.execute("ALTER TABLE doc_chapters RENAME TO doc_chapters_pre_owner")
            conn.execute(_CHAPTERS_SCHEMA)
            conn.execute(
                "INSERT INTO doc_chapters "
                "(owner_id, filename, chapters_json, updated_at) "
                "SELECT '', filename, chapters_json, updated_at "
                "FROM doc_chapters_pre_owner"
            )
            conn.execute("DROP TABLE doc_chapters_pre_owner")
        elif not columns:
            conn.execute(_CHAPTERS_SCHEMA)
        conn.execute(_CHAPTER_CACHE_SCHEMA)
        conn.execute("COMMIT")
        _SCHEMA_READY.add(str(CHAPTERS_DB))
    except Exception:
        conn.execute("ROLLBACK")
        conn.close()
        raise
    return conn


def _load_chapters(filename: str = "", owner_id: str = ""):
    tid = tenant_key(owner_id)
    conn = _get_chapters_conn()
    if filename:
        row = conn.execute(
            "SELECT chapters_json FROM doc_chapters "
            "WHERE owner_id = ? AND filename = ?",
            (tid, filename),
        ).fetchone()
        conn.close()
        return json.loads(row[0]) if row else []
    rows = conn.execute(
        "SELECT filename, chapters_json FROM doc_chapters WHERE owner_id = ?",
        (tid,),
    ).fetchall()
    conn.close()
    return {r[0]: json.loads(r[1]) for r in rows}


def _save_chapters(filename: str, chapters: list, owner_id: str = ""):
    tid = tenant_key(owner_id)
    conn = _get_chapters_conn()
    conn.execute(
        "INSERT OR REPLACE INTO doc_chapters "
        "(owner_id, filename, chapters_json, updated_at) VALUES (?, ?, ?, ?)",
        (tid, filename, json.dumps(chapters, ensure_ascii=False), time.time()),
    )
    conn.commit()
    conn.close()
