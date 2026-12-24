"""Notes are standalone records: ``storage/notes/<note_id>.json``.

A note never owns a document and a document never owns a note — the only
link is the ``source`` string inside each note (plus the user's own
``requirements``).  That keeps the note layer free to grow (multiple notes
per source, edits, future video sources) without a hierarchy to migrate.

The record shape::

    {"id", "owner_id", "source", "title", "requirements", "notes",
     "digest", "model", "chapters", "usage", "last_usage",
     "created_at", "updated_at"}

``owner_id`` is the authenticated user's id (normalized through
:func:`src.tenancy.tenant_key`).  Records written before isolation have no
owner field and belong to the legacy tenant; only the dev user and (for
reads) admins can see them.

``usage`` is the token/time cost of the last full generation; ``last_usage``
is the cost of the last refine run.  ``list_notes`` returns everything except
the body, so the sidebar can show dozens of notes without reading megabytes
of Markdown.
"""

from __future__ import annotations

import hashlib
import re
import secrets
import threading
from pathlib import Path

from ..json_records import read_json as _read
from ..json_records import utc_now as _now
from ..json_records import write_json_atomic
from ..tenancy import tenant_key

PROJECT_ROOT = Path(__file__).resolve().parents[2]
NOTES_DIR = PROJECT_ROOT / "storage" / "notes"

NOTE_ID_RE = re.compile(r"^[0-9a-f]{12}$")

_write_lock = threading.Lock()


def _path(note_id: str) -> Path:
    if not isinstance(note_id, str) or not NOTE_ID_RE.match(note_id):
        raise ValueError(f"invalid note id: {note_id!r}")
    return NOTES_DIR / f"{note_id}.json"


def _write(record: dict) -> None:
    with _write_lock:
        write_json_atomic(record, _path(record["id"]))


def _meta(record: dict) -> dict:
    meta = {k: v for k, v in record.items() if k != "notes"}
    meta["chars"] = len(record.get("notes") or "")
    return meta


def default_title(source: str) -> str:
    stem = Path(source).stem or source
    return f"{stem} 学习笔记"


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


def list_notes(
    source: str | None = None,
    *,
    owner_id: str = "",
    include_legacy: bool = False,
) -> list[dict]:
    """Note metadata (no body), newest first, optionally filtered by source."""
    migrate_legacy()
    if not NOTES_DIR.is_dir():
        return []
    notes = []
    for path in NOTES_DIR.glob("*.json"):
        record = _read(path)
        if not record or not record.get("id"):
            continue
        if source and record.get("source") != source:
            continue
        if not _visible(record, owner_id, include_legacy):
            continue
        notes.append(_meta(record))
    notes.sort(key=lambda n: n.get("updated_at") or "", reverse=True)
    return notes


def get(
    note_id: str,
    *,
    owner_id: str = "",
    include_legacy: bool = False,
) -> dict | None:
    try:
        path = _path(note_id)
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
    """An existing note for this source whose content digest matches."""
    if not digest:
        return None
    for meta in list_notes(
        source, owner_id=owner_id, include_legacy=include_legacy
    ):
        if meta.get("digest") == digest:
            return get(
                meta["id"], owner_id=owner_id, include_legacy=include_legacy
            )
    return None


def create(
    source: str,
    markdown: str,
    *,
    title: str = "",
    requirements: str = "",
    digest: str = "",
    model: str = "",
    chapters: int = 0,
    chapter_titles: list[str] | None = None,
    target_chars: int = 0,
    usage: dict | None = None,
    owner_id: str = "",
) -> dict:
    now = _now()
    record = {
        "id": _new_id(),
        "owner_id": tenant_key(owner_id),
        "source": source,
        "title": (title or "").strip() or default_title(source),
        "requirements": (requirements or "").strip(),
        "notes": markdown,
        "digest": digest,
        "model": model,
        "chapters": chapters,
        "chapter_titles": list(chapter_titles or []),
        "target_chars": int(target_chars or 0),
        "usage": dict(usage or {}),
        "created_at": now,
        "updated_at": now,
    }
    _write(record)
    return record


def update(
    note_id: str,
    *,
    owner_id: str = "",
    include_legacy: bool = False,
    **fields,
) -> dict | None:
    """Patch a note in place. Unknown or immutable fields are ignored."""
    record = get(note_id, owner_id=owner_id, include_legacy=include_legacy)
    if record is None:
        return None
    for key in (
        "notes",
        "title",
        "requirements",
        "digest",
        "model",
        "chapters",
        "chapter_titles",
        "target_chars",
        "usage",
        "last_usage",
    ):
        if key in fields and fields[key] is not None:
            record[key] = fields[key]
    record["updated_at"] = _now()
    _write(record)
    return record


def delete(
    note_id: str,
    *,
    owner_id: str = "",
    include_legacy: bool = False,
) -> bool:
    if get(note_id, owner_id=owner_id, include_legacy=include_legacy) is None:
        return False
    try:
        path = _path(note_id)
    except ValueError:
        return False
    if path.is_file():
        path.unlink()
        return True
    return False


def _new_id() -> str:
    while True:
        note_id = secrets.token_hex(6)
        if not (NOTES_DIR / f"{note_id}.json").exists():
            return note_id


# ── One-shot migration of the old per-document files ────────────────────
#
# P1 stored exactly one note per document as ``<sha1(filename)>.json``.
# Those files have no ``id``; import them as ordinary notes and rename the
# file to ``*.json.legacy`` so they are read at most once.

_legacy_lock = threading.Lock()


def migrate_legacy() -> int:
    if not NOTES_DIR.is_dir():
        return 0
    with _legacy_lock:
        moved = 0
        for path in NOTES_DIR.glob("*.json"):
            record = _read(path)
            if not record or record.get("id") or not record.get("filename"):
                continue
            source = record["filename"]
            note = create(
                source,
                record.get("notes") or "",
                title=default_title(source),
                requirements="",
                digest=record.get("digest") or "",
                model=record.get("model") or "",
                chapters=int(record.get("chapters") or 0),
            )
            updated = record.get("updated_at")
            if updated:
                note["created_at"] = note["updated_at"] = updated
                _write(note)
            path.rename(path.with_suffix(".json.legacy"))
            moved += 1
        return moved


def legacy_path(filename: str) -> Path:
    """Path the P1 single-note layout used (kept for tests/migration)."""
    digest = hashlib.sha1(filename.encode("utf-8")).hexdigest()[:20]
    return NOTES_DIR / f"{digest}.json"
