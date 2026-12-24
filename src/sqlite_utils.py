"""Shared SQLite connection defaults for multi-process deployments.

SQLite is the single source of truth for sessions, the knowledge graph,
chapter metadata and escalation state.  With more than one uvicorn worker,
several processes write the same database; the default 5-second busy timeout
is short enough that a burst of imports produces ``database is locked``
instead of waiting for the current writer.

Every store should open connections through :func:`connect` so the journal
mode and timeout stay consistent.  ``isolation_level`` is left at the sqlite3
default: existing code relies on ``with conn:`` committing implicitly.
"""

from __future__ import annotations

import logging
import sqlite3
from pathlib import Path

logger = logging.getLogger(__name__)

DEFAULT_TIMEOUT = 30.0


def connect(
    path: str | Path,
    *,
    timeout: float = DEFAULT_TIMEOUT,
    isolation_level: str | None = "",
) -> sqlite3.Connection:
    """Open a connection tuned for concurrent readers + a single writer.

    WAL lets readers run while one process writes; ``busy_timeout`` makes the
    other writers wait instead of failing immediately.
    """
    conn = sqlite3.connect(
        str(path), timeout=timeout, isolation_level=isolation_level,
    )
    try:
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        conn.execute(f"PRAGMA busy_timeout={int(timeout * 1000)}")
    except sqlite3.OperationalError as exc:
        # A read-only filesystem still has to fail later with a useful error,
        # but connection setup itself should not crash the whole app.
        logger.warning("SQLite pragma setup failed for %s: %s", path, exc)
    return conn
