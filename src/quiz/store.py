"""Quizzes live in ``storage/quizzes/<quiz_id>.json``.

One file holds the whole question set so export, per-question editing and
deletion are plain read-modify-write operations.  ``list_quizzes`` strips the
questions, which keeps the sidebar fast even for long sets.

Record shape::

    {"id", "owner_id", "source", "title", "requirements", "chapters",
     "types", "difficulty", "count", "digest", "model", "prompt_version",
     "usage", "last_usage", "coverage", "questions", "created_at",
     "updated_at"}

``owner_id`` is the authenticated user's id (normalized through
:func:`src.tenancy.tenant_key`).  Records written before isolation have no
owner field and belong to the legacy tenant; only the dev user and (for
reads) admins can see them.

``usage`` is the token/time cost of the last full generation; ``last_usage``
is the cost of the last single-question replacement.
"""

from __future__ import annotations

import re
import secrets
import threading
from pathlib import Path

from ..json_records import read_json as _read
from ..json_records import utc_now as _now
from ..json_records import write_json_atomic
from ..tenancy import tenant_key

PROJECT_ROOT = Path(__file__).resolve().parents[2]
QUIZZES_DIR = PROJECT_ROOT / "storage" / "quizzes"

QUIZ_ID_RE = re.compile(r"^[0-9a-f]{12}$")
QUESTION_ID_RE = re.compile(r"^q[0-9]{1,3}$")

_write_lock = threading.Lock()


def _path(quiz_id: str) -> Path:
    if not isinstance(quiz_id, str) or not QUIZ_ID_RE.match(quiz_id):
        raise ValueError(f"invalid quiz id: {quiz_id!r}")
    return QUIZZES_DIR / f"{quiz_id}.json"


def _write(record: dict) -> None:
    with _write_lock:
        write_json_atomic(record, _path(record["id"]))


def _meta(record: dict) -> dict:
    meta = {k: v for k, v in record.items() if k != "questions"}
    meta["question_count"] = len(record.get("questions") or [])
    return meta


def default_title(source: str) -> str:
    stem = Path(source).stem or source
    return f"{stem} 练习题"


def _record_owner(record: dict) -> str:
    return tenant_key(record.get("owner_id") or "")


def _visible(record: dict, owner_id: str, include_legacy: bool) -> bool:
    """Whether ``owner_id`` may see/change ``record``.

    An empty scope is the dev/legacy tenant and keeps the old unscoped
    behaviour.  Real owners only match their own records, plus pre-isolation
    records when ``include_legacy`` is set (admins on read paths).
    """
    scope = tenant_key(owner_id)
    if not scope:
        return True
    record_owner = _record_owner(record)
    return record_owner == scope or (include_legacy and not record_owner)


def list_quizzes(
    source: str | None = None,
    *,
    owner_id: str = "",
    include_legacy: bool = False,
) -> list[dict]:
    """Quiz metadata (no questions), newest first, optionally by source."""
    if not QUIZZES_DIR.is_dir():
        return []
    quizzes = []
    for path in QUIZZES_DIR.glob("*.json"):
        record = _read(path)
        if not record or not record.get("id"):
            continue
        if source and record.get("source") != source:
            continue
        if not _visible(record, owner_id, include_legacy):
            continue
        quizzes.append(_meta(record))
    quizzes.sort(key=lambda q: q.get("updated_at") or "", reverse=True)
    return quizzes


def get(
    quiz_id: str,
    *,
    owner_id: str = "",
    include_legacy: bool = False,
) -> dict | None:
    try:
        path = _path(quiz_id)
    except ValueError:
        return None
    if not path.is_file():
        return None
    record = _read(path)
    if not record or not _visible(record, owner_id, include_legacy):
        return None
    return record


def find(
    source: str,
    digest: str,
    *,
    owner_id: str = "",
    include_legacy: bool = False,
) -> dict | None:
    """An existing quiz for this source whose generation digest matches."""
    if not digest:
        return None
    for meta in list_quizzes(
        source, owner_id=owner_id, include_legacy=include_legacy
    ):
        if meta.get("digest") == digest:
            return get(
                meta["id"], owner_id=owner_id, include_legacy=include_legacy
            )
    return None


def create(
    source: str,
    questions: list[dict],
    *,
    title: str = "",
    requirements: str = "",
    chapters: list[str] | None = None,
    types: list[str] | None = None,
    difficulty: str = "mixed",
    count: int = 0,
    digest: str = "",
    model: str = "",
    prompt_version: str = "",
    usage: dict | None = None,
    coverage: dict | None = None,
    owner_id: str = "",
) -> dict:
    now = _now()
    record = {
        "id": _new_id(),
        "owner_id": tenant_key(owner_id),
        "source": source,
        "title": (title or "").strip() or default_title(source),
        "requirements": (requirements or "").strip(),
        "chapters": list(chapters or []),
        "types": list(types or []),
        "difficulty": difficulty,
        "count": int(count or 0),
        "digest": digest,
        "model": model,
        "prompt_version": prompt_version,
        "usage": dict(usage or {}),
        "coverage": dict(coverage or {}),
        "questions": list(questions),
        "created_at": now,
        "updated_at": now,
    }
    _write(record)
    return record


def update(
    quiz_id: str,
    *,
    owner_id: str = "",
    include_legacy: bool = False,
    **fields,
) -> dict | None:
    """Patch a quiz in place. Unknown or immutable fields are ignored."""
    record = get(quiz_id, owner_id=owner_id, include_legacy=include_legacy)
    if record is None:
        return None
    for key in (
        "questions",
        "title",
        "requirements",
        "chapters",
        "types",
        "difficulty",
        "count",
        "digest",
        "model",
        "prompt_version",
        "usage",
        "last_usage",
        "coverage",
    ):
        if key in fields and fields[key] is not None:
            record[key] = fields[key]
    record["updated_at"] = _now()
    _write(record)
    return record


def delete(
    quiz_id: str,
    *,
    owner_id: str = "",
    include_legacy: bool = False,
) -> bool:
    if get(quiz_id, owner_id=owner_id, include_legacy=include_legacy) is None:
        return False
    try:
        path = _path(quiz_id)
    except ValueError:
        return False
    if path.is_file():
        path.unlink()
        return True
    return False


def _new_id() -> str:
    while True:
        quiz_id = secrets.token_hex(6)
        if not (QUIZZES_DIR / f"{quiz_id}.json").exists():
            return quiz_id
