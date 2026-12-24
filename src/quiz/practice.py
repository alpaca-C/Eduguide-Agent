"""Practice attempts and the mistake book (S2).

SQLite is used here, unlike the one-JSON-file-per-record quiz/note stores:
attempts are an append-only log and the mistake book is an aggregation over
it.  Keeping that in a separate database also means deleting or regenerating
a quiz never erases what the learner already got wrong.

Tables::

    attempts — one row per submitted answer (question snapshot + verdict)
    mistakes — one row per (source, type, normalized stem), with a snapshot

``mistakes.status`` is ``learning`` until the learner answers correctly
``MASTER_STREAK`` times in a row, then ``mastered``.  Mastered rows stay in
the table so the history is visible, but the default list hides them.

Every row carries ``owner_id`` (normalized with
:func:`src.tenancy.tenant_key`).  The mistake identity is
``(owner_id, question_key)`` so two users answering the same stem do not
overwrite each other's streak.  Rows written before isolation default to the
legacy tenant (``""``).

No LLM calls: grading is delegated to :mod:`src.quiz.grading`.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from ..json_records import utc_now
from ..sqlite_utils import connect as sqlite_connect
from ..tenancy import tenant_key
from . import grading

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DB_PATH = PROJECT_ROOT / "storage" / "practice.db"

MASTER_STREAK = 2
MISTAKE_LEARNING = "learning"
MISTAKE_MASTERED = "mastered"

_ATTEMPTS_TABLE = """
CREATE TABLE IF NOT EXISTS attempts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    owner_id TEXT NOT NULL DEFAULT '',
    quiz_id TEXT NOT NULL,
    quiz_title TEXT NOT NULL DEFAULT '',
    source TEXT NOT NULL DEFAULT '',
    question_key TEXT NOT NULL,
    question_id TEXT NOT NULL DEFAULT '',
    question_snapshot TEXT NOT NULL,
    user_answer TEXT NOT NULL,
    status TEXT NOT NULL,
    score REAL,
    detail TEXT NOT NULL DEFAULT '{}',
    duration_ms INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL
);
"""

_MISTAKES_TABLE = """
CREATE TABLE IF NOT EXISTS mistakes (
    owner_id TEXT NOT NULL DEFAULT '',
    question_key TEXT NOT NULL,
    source TEXT NOT NULL DEFAULT '',
    quiz_id TEXT NOT NULL DEFAULT '',
    quiz_title TEXT NOT NULL DEFAULT '',
    question_snapshot TEXT NOT NULL,
    wrong_count INTEGER NOT NULL DEFAULT 0,
    correct_streak INTEGER NOT NULL DEFAULT 0,
    status TEXT NOT NULL DEFAULT 'learning',
    first_seen_at TEXT NOT NULL,
    last_seen_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (owner_id, question_key)
);
"""

_INDEXES = (
    "CREATE INDEX IF NOT EXISTS idx_attempts_owner_quiz "
    "ON attempts (owner_id, quiz_id, created_at)",
    "CREATE INDEX IF NOT EXISTS idx_attempts_owner_key "
    "ON attempts (owner_id, question_key, created_at)",
    "CREATE INDEX IF NOT EXISTS idx_mistakes_owner_status "
    "ON mistakes (owner_id, status, updated_at)",
)

_SCHEMA = "\n".join(
    [_ATTEMPTS_TABLE, _MISTAKES_TABLE, *[f"{sql};" for sql in _INDEXES]]
)

_ATTEMPT_COLUMNS = (
    "id, owner_id, quiz_id, quiz_title, source, question_key, question_id, "
    "question_snapshot, user_answer, status, score, detail, duration_ms, "
    "created_at"
)
_MISTAKE_COLUMNS = (
    "owner_id, question_key, source, quiz_id, quiz_title, question_snapshot, "
    "wrong_count, correct_streak, status, first_seen_at, last_seen_at, "
    "updated_at"
)


# ── Connection / serialization helpers ──────────────────────────────────

def _columns(conn: sqlite3.Connection, table: str) -> set[str]:
    return {row[1] for row in conn.execute(f"PRAGMA table_info({table})")}


def _needs_owner_migration(conn: sqlite3.Connection) -> bool:
    for table in ("attempts", "mistakes"):
        columns = _columns(conn, table)
        if columns and "owner_id" not in columns:
            return True
    return False


def _migrate_owner(conn: sqlite3.Connection) -> None:
    """Rebuild pre-isolation tables with ``owner_id`` (old rows → legacy)."""
    conn.execute("BEGIN IMMEDIATE")
    try:
        renamed: dict[str, bool] = {}
        for table in ("attempts", "mistakes"):
            columns = _columns(conn, table)
            renamed[table] = bool(columns) and "owner_id" not in columns
            if renamed[table]:
                conn.execute(
                    f"ALTER TABLE {table} RENAME TO {table}_pre_owner"
                )
        conn.execute(_ATTEMPTS_TABLE)
        conn.execute(_MISTAKES_TABLE)
        for sql in _INDEXES:
            conn.execute(sql)
        if renamed["attempts"]:
            conn.execute(
                f"INSERT INTO attempts ({_ATTEMPT_COLUMNS}) "
                "SELECT id, '', quiz_id, quiz_title, source, question_key, "
                "question_id, question_snapshot, user_answer, status, score, "
                "detail, duration_ms, created_at FROM attempts_pre_owner"
            )
            conn.execute("DROP TABLE attempts_pre_owner")
        if renamed["mistakes"]:
            conn.execute(
                f"INSERT INTO mistakes ({_MISTAKE_COLUMNS}) "
                "SELECT '', question_key, source, quiz_id, quiz_title, "
                "question_snapshot, wrong_count, correct_streak, status, "
                "first_seen_at, last_seen_at, updated_at "
                "FROM mistakes_pre_owner"
            )
            conn.execute("DROP TABLE mistakes_pre_owner")
        conn.execute("COMMIT")
    except Exception:
        conn.execute("ROLLBACK")
        raise


def _connect() -> sqlite3.Connection:
    path = Path(DB_PATH)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite_connect(path)
    conn.row_factory = sqlite3.Row
    if _needs_owner_migration(conn):
        conn.close()
        conn = sqlite_connect(path, isolation_level=None)
        conn.row_factory = sqlite3.Row
        _migrate_owner(conn)
    conn.executescript(_SCHEMA)
    return conn


def _snapshot(question: dict) -> str:
    return json.dumps(question, ensure_ascii=False)


def _answer_json(answer: object) -> str:
    values = list(answer) if isinstance(answer, (list, tuple)) else [answer]
    return json.dumps(values, ensure_ascii=False)


def _attempt_from_row(row: sqlite3.Row) -> dict:
    return {
        "id": row["id"],
        "quiz_id": row["quiz_id"],
        "quiz_title": row["quiz_title"],
        "source": row["source"],
        "question_key": row["question_key"],
        "question_id": row["question_id"],
        "user_answer": json.loads(row["user_answer"] or "[]"),
        "status": row["status"],
        "score": row["score"],
        "detail": json.loads(row["detail"] or "{}"),
        "duration_ms": row["duration_ms"],
        "created_at": row["created_at"],
    }


def _mistake_from_row(row: sqlite3.Row) -> dict:
    return {
        "question_key": row["question_key"],
        "source": row["source"],
        "quiz_id": row["quiz_id"],
        "quiz_title": row["quiz_title"],
        "question": json.loads(row["question_snapshot"] or "{}"),
        "wrong_count": row["wrong_count"],
        "correct_streak": row["correct_streak"],
        "status": row["status"],
        "first_seen_at": row["first_seen_at"],
        "last_seen_at": row["last_seen_at"],
        "updated_at": row["updated_at"],
    }


def _payload(attempt: dict, mistake: dict | None) -> dict:
    """Flat shape shared by submit / review / redo responses."""
    return {
        "attempt_id": attempt["id"],
        "attempt": attempt,
        "question_id": attempt["question_id"],
        "question_key": attempt["question_key"],
        "status": attempt["status"],
        "score": attempt["score"],
        "detail": attempt["detail"],
        "mistake": mistake,
    }


# ── Mistake book mutations ──────────────────────────────────────────────

def _upsert_wrong(
    conn: sqlite3.Connection,
    *,
    owner_id: str,
    key: str,
    source: str,
    quiz_id: str,
    quiz_title: str,
    snapshot: str,
    now: str,
) -> None:
    conn.execute(
        """
        INSERT INTO mistakes
            (owner_id, question_key, source, quiz_id, quiz_title,
             question_snapshot, wrong_count, correct_streak, status,
             first_seen_at, last_seen_at, updated_at)
        VALUES (?, ?, ?, ?, ?, ?, 1, 0, 'learning', ?, ?, ?)
        ON CONFLICT(owner_id, question_key) DO UPDATE SET
            source = excluded.source,
            quiz_id = excluded.quiz_id,
            quiz_title = excluded.quiz_title,
            question_snapshot = excluded.question_snapshot,
            wrong_count = mistakes.wrong_count + 1,
            correct_streak = 0,
            status = 'learning',
            last_seen_at = excluded.last_seen_at,
            updated_at = excluded.updated_at
        """,
        (owner_id, key, source, quiz_id, quiz_title, snapshot, now, now, now),
    )


def _bump_correct(
    conn: sqlite3.Connection,
    key: str,
    now: str,
    *,
    owner_id: str = "",
    snapshot: str | None = None,
) -> None:
    """Advance a known mistake's streak; a first-time correct answer is a no-op."""
    conn.execute(
        """
        UPDATE mistakes SET
            correct_streak = correct_streak + 1,
            status = CASE WHEN correct_streak + 1 >= ? THEN ? ELSE ? END,
            question_snapshot = COALESCE(?, question_snapshot),
            last_seen_at = ?,
            updated_at = ?
        WHERE owner_id = ? AND question_key = ?
        """,
        (
            MASTER_STREAK, MISTAKE_MASTERED, MISTAKE_LEARNING,
            snapshot, now, now, owner_id, key,
        ),
    )


def _get_mistake(
    conn: sqlite3.Connection, key: str, owner_id: str = ""
) -> dict | None:
    row = conn.execute(
        "SELECT * FROM mistakes WHERE owner_id = ? AND question_key = ?",
        (owner_id, key),
    ).fetchone()
    return _mistake_from_row(row) if row else None


# ── Public API ──────────────────────────────────────────────────────────

def record_attempt(
    *,
    quiz_id: str,
    quiz_title: str,
    source: str,
    question: dict,
    user_answer: object,
    duration_ms: int = 0,
    owner_id: str = "",
) -> dict:
    """Grade and persist one answer, updating the mistake book when wrong."""
    scope = tenant_key(owner_id)
    verdict = grading.grade_question(question, user_answer)
    key = grading.question_key(question, source)
    snapshot = _snapshot(question)
    user_json = _answer_json(user_answer)
    detail_json = json.dumps(verdict["detail"], ensure_ascii=False)
    now = utc_now()

    conn = _connect()
    try:
        cursor = conn.execute(
            """
            INSERT INTO attempts
                (owner_id, quiz_id, quiz_title, source, question_key,
                 question_id, question_snapshot, user_answer, status, score,
                 detail, duration_ms, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                scope, quiz_id, quiz_title, source, key,
                str(question.get("id") or ""), snapshot, user_json,
                verdict["status"], verdict["score"], detail_json,
                int(duration_ms or 0), now,
            ),
        )
        attempt_id = cursor.lastrowid

        if verdict["status"] == grading.STATUS_WRONG:
            _upsert_wrong(
                conn, owner_id=scope, key=key, source=source,
                quiz_id=quiz_id, quiz_title=quiz_title, snapshot=snapshot,
                now=now,
            )
        elif verdict["status"] == grading.STATUS_CORRECT:
            _bump_correct(conn, key, now, owner_id=scope, snapshot=snapshot)

        conn.commit()
        row = conn.execute(
            "SELECT * FROM attempts WHERE id = ?", (attempt_id,)
        ).fetchone()
        mistake = _get_mistake(conn, key, scope)
        return _payload(_attempt_from_row(row), mistake)
    finally:
        conn.close()


def _scope_clause(
    owner_id: str, include_legacy: bool
) -> tuple[str, tuple[object, ...]]:
    """SQL fragment restricting rows to an owner (empty = unscoped/dev)."""
    scope = tenant_key(owner_id)
    if not scope:
        return "", ()
    if include_legacy:
        return " AND owner_id IN (?, '')", (scope,)
    return " AND owner_id = ?", (scope,)


def review_attempt(
    attempt_id: int,
    result: str,
    *,
    owner_id: str = "",
    include_legacy: bool = False,
) -> dict | None:
    """Override a pending/ungraded verdict (or flip a graded one).

    Only a real status change touches the mistake book, so replaying the
    same action does not inflate counters.
    """
    result = str(result or "").strip().lower()
    if result not in ("correct", "wrong"):
        raise ValueError("result must be 'correct' or 'wrong'")

    clause, params = _scope_clause(owner_id, include_legacy)
    conn = _connect()
    try:
        row = conn.execute(
            f"SELECT * FROM attempts WHERE id = ?{clause}",
            (attempt_id, *params),
        ).fetchone()
        if row is None:
            return None

        record_owner = row["owner_id"] or ""
        now = utc_now()
        if row["status"] != result:
            detail = json.loads(row["detail"] or "{}")
            detail["message"] = "已确认回答正确" if result == "correct" else "已确认回答错误"
            conn.execute(
                "UPDATE attempts SET status = ?, score = ?, detail = ? WHERE id = ?",
                (result, 1.0 if result == "correct" else 0.0,
                 json.dumps(detail, ensure_ascii=False), attempt_id),
            )
            if result == "wrong":
                _upsert_wrong(
                    conn,
                    owner_id=record_owner,
                    key=row["question_key"],
                    source=row["source"],
                    quiz_id=row["quiz_id"],
                    quiz_title=row["quiz_title"],
                    snapshot=row["question_snapshot"],
                    now=now,
                )
            else:
                _bump_correct(
                    conn, row["question_key"], now,
                    owner_id=record_owner,
                    snapshot=row["question_snapshot"],
                )
            conn.commit()

        updated = _attempt_from_row(
            conn.execute("SELECT * FROM attempts WHERE id = ?", (attempt_id,)).fetchone()
        )
        mistake = _get_mistake(conn, row["question_key"], record_owner)
        return _payload(updated, mistake)
    finally:
        conn.close()


def review_mistake(
    question_key: str,
    result: str,
    *,
    owner_id: str = "",
    include_legacy: bool = False,
) -> dict | None:
    """Manual action from the mistake book (no specific attempt to amend).

    ``correct`` marks the item mastered immediately; ``wrong`` records another
    miss and returns it to learning.
    """
    result = str(result or "").strip().lower()
    if result not in ("correct", "wrong"):
        raise ValueError("result must be 'correct' or 'wrong'")

    clause, params = _scope_clause(owner_id, include_legacy)
    conn = _connect()
    try:
        row = conn.execute(
            f"SELECT owner_id FROM mistakes WHERE question_key = ?{clause}",
            (question_key, *params),
        ).fetchone()
        if row is None:
            return None
        record_owner = row["owner_id"] or ""

        now = utc_now()
        if result == "correct":
            conn.execute(
                """
                UPDATE mistakes SET
                    correct_streak = CASE WHEN correct_streak < ? THEN ? ELSE correct_streak END,
                    status = ?, last_seen_at = ?, updated_at = ?
                WHERE owner_id = ? AND question_key = ?
                """,
                (
                    MASTER_STREAK, MASTER_STREAK, MISTAKE_MASTERED, now, now,
                    record_owner, question_key,
                ),
            )
        else:
            conn.execute(
                """
                UPDATE mistakes SET
                    wrong_count = wrong_count + 1,
                    correct_streak = 0,
                    status = ?,
                    last_seen_at = ?,
                    updated_at = ?
                WHERE owner_id = ? AND question_key = ?
                """,
                (MISTAKE_LEARNING, now, now, record_owner, question_key),
            )
        conn.commit()
        return _get_mistake(conn, question_key, record_owner)
    finally:
        conn.close()


def redo_mistake(
    question_key: str,
    answer: object,
    duration_ms: int = 0,
    *,
    owner_id: str = "",
    include_legacy: bool = False,
) -> dict | None:
    """Answer a mistake-book item again, independent of the original quiz.

    The snapshot (not the live quiz) is used, so a deleted quiz or a
    regenerated question id cannot break the review loop.
    """
    clause, params = _scope_clause(owner_id, include_legacy)
    conn = _connect()
    try:
        row = conn.execute(
            f"SELECT * FROM mistakes WHERE question_key = ?{clause}",
            (question_key, *params),
        ).fetchone()
        if row is None:
            return None
        mistake = _mistake_from_row(row)
        record_owner = row["owner_id"] or ""
    finally:
        conn.close()

    question = mistake["question"] or {}
    return record_attempt(
        quiz_id=mistake["quiz_id"],
        quiz_title=mistake["quiz_title"],
        source=mistake["source"],
        question=question,
        user_answer=answer,
        duration_ms=duration_ms,
        owner_id=record_owner,
    )


def list_mistakes(
    status: str = MISTAKE_LEARNING,
    source: str | None = None,
    *,
    owner_id: str = "",
    include_legacy: bool = False,
) -> dict:
    """Mistake rows plus counts, newest activity first.

    ``status`` accepts ``learning`` / ``mastered`` / ``all`` (or empty).
    Counts always cover both statuses, optionally limited to one source.
    ``owner_id`` restricts rows to one tenant; empty keeps legacy behaviour.
    """
    status = str(status or "all").strip().lower()
    base_where: list[str] = []
    base_params: list[object] = []
    scope = tenant_key(owner_id)
    if scope:
        if include_legacy:
            base_where.append("owner_id IN (?, '')")
        else:
            base_where.append("owner_id = ?")
        base_params.append(scope)
    if source:
        base_where.append("source = ?")
        base_params.append(source)

    where = list(base_where)
    params = list(base_params)
    if status in (MISTAKE_LEARNING, MISTAKE_MASTERED):
        where.append("status = ?")
        params.append(status)

    sql = "SELECT * FROM mistakes"
    if where:
        sql += " WHERE " + " AND ".join(where)
    sql += " ORDER BY updated_at DESC"

    conn = _connect()
    try:
        rows = conn.execute(sql, params).fetchall()
        count_where = " WHERE " + " AND ".join(base_where) if base_where else ""
        counts = conn.execute(
            f"SELECT status, COUNT(*) AS n FROM mistakes{count_where} GROUP BY status",
            base_params,
        ).fetchall()
        summary = {MISTAKE_LEARNING: 0, MISTAKE_MASTERED: 0}
        for row in counts:
            summary[row["status"]] = row["n"]
        summary["total"] = summary[MISTAKE_LEARNING] + summary[MISTAKE_MASTERED]
        return {
            "mistakes": [_mistake_from_row(row) for row in rows],
            "summary": summary,
        }
    finally:
        conn.close()


def delete_mistake(
    question_key: str,
    *,
    owner_id: str = "",
    include_legacy: bool = False,
) -> bool:
    clause, params = _scope_clause(owner_id, include_legacy)
    conn = _connect()
    try:
        row = conn.execute(
            f"SELECT owner_id FROM mistakes WHERE question_key = ?{clause}",
            (question_key, *params),
        ).fetchone()
        if row is None:
            return False
        cursor = conn.execute(
            "DELETE FROM mistakes WHERE owner_id = ? AND question_key = ?",
            (row["owner_id"] or "", question_key),
        )
        conn.commit()
        return cursor.rowcount > 0
    finally:
        conn.close()


def get_attempt(
    attempt_id: int,
    *,
    owner_id: str = "",
    include_legacy: bool = False,
) -> dict | None:
    clause, params = _scope_clause(owner_id, include_legacy)
    conn = _connect()
    try:
        row = conn.execute(
            f"SELECT * FROM attempts WHERE id = ?{clause}",
            (attempt_id, *params),
        ).fetchone()
        return _attempt_from_row(row) if row else None
    finally:
        conn.close()
