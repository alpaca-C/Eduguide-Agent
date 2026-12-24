"""File-backed storage for video jobs.

Each job lives in ``storage/videos/<job_id>/``:

    source.<ext>   the uploaded media
    job.json       status, metadata, transcript segments, notes
    mcp.log        stderr from the local-whisper MCP server (for debugging)

One JSON file per job keeps the module dependency-free and makes a failed job
easy to inspect by hand.  Writes go through a temp file + ``replace`` so a
crash cannot leave a half-written job.json.

Jobs carry ``owner_id`` (normalized with :func:`src.tenancy.tenant_key`).
Pre-isolation jobs have no owner field and belong to the legacy tenant.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path

from ..tenancy import tenant_key

PROJECT_ROOT = Path(__file__).resolve().parents[2]
VIDEOS_DIR = PROJECT_ROOT / "storage" / "videos"
JOB_FILE = "job.json"

_JOB_ID_RE = re.compile(r"^[0-9a-f]{12}$")
_write_lock = threading.Lock()


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def job_dir(job_id: str) -> Path:
    """Return the job directory, rejecting anything that could escape it."""
    if not _JOB_ID_RE.fullmatch(job_id or ""):
        raise KeyError(f"Invalid job id: {job_id!r}")
    return VIDEOS_DIR / job_id


def _job_path(job_id: str) -> Path:
    return job_dir(job_id) / JOB_FILE


def _empty_job(job_id: str) -> dict:
    return {
        "id": job_id,
        "owner_id": "",
        "title": "",
        "filename": "",
        "source": "",
        "origin": "local",
        "status": "uploaded",
        "created_at": _now(),
        "duration_s": 0.0,
        "size_bytes": 0,
        "has_video": False,
        "language": "",
        "model": "",
        "data_source": "",
        "segments": [],
        "text": "",
        "notes": "",
        "notes_status": "none",
        "error": "",
    }


def create_job(filename: str, suffix: str, *, owner_id: str = "") -> dict:
    """Create the job directory and metadata; the caller writes the file."""
    job_id = uuid.uuid4().hex[:12]
    job_dir(job_id).mkdir(parents=True, exist_ok=False)
    job = _empty_job(job_id)
    job.update(
        owner_id=tenant_key(owner_id),
        title=Path(filename).stem or filename,
        filename=filename,
        source=f"source{suffix.lower()}",
    )
    save_job(job)
    return job


def create_bilibili_job(
    *,
    title: str,
    bvid: str,
    page: int,
    page_title: str,
    pages: list[dict],
    duration_s: float,
    source_url: str,
    uploader: str = "",
    data_source: str = "",
    owner_id: str = "",
) -> dict:
    """Create a job backed by a Bilibili video instead of a local file."""
    job_id = uuid.uuid4().hex[:12]
    job_dir(job_id).mkdir(parents=True, exist_ok=False)
    job = _empty_job(job_id)
    job.update(
        owner_id=tenant_key(owner_id),
        title=title,
        origin="bilibili",
        bvid=bvid,
        page=page,
        page_title=page_title,
        pages=pages,
        duration_s=float(duration_s or 0),
        source_url=source_url,
        uploader=uploader,
        data_source=data_source,
    )
    save_job(job)
    return job


def save_job(job: dict) -> None:
    directory = job_dir(job["id"])
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / JOB_FILE
    tmp = directory / f"{JOB_FILE}.tmp"
    with _write_lock:
        tmp.write_text(json.dumps(job, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, target)


def _visible(job: dict, owner_id: str, include_legacy: bool) -> bool:
    scope = tenant_key(owner_id)
    if not scope:
        return True
    record_owner = tenant_key(job.get("owner_id") or "")
    return record_owner == scope or (include_legacy and not record_owner)


def load_job(
    job_id: str,
    *,
    owner_id: str = "",
    include_legacy: bool = False,
) -> dict:
    path = _job_path(job_id)
    if not path.is_file():
        raise KeyError(job_id)
    job = json.loads(path.read_text(encoding="utf-8"))
    if not _visible(job, owner_id, include_legacy):
        raise KeyError(job_id)
    return job


def list_jobs(
    *, owner_id: str = "", include_legacy: bool = False
) -> list[dict]:
    if not VIDEOS_DIR.is_dir():
        return []
    jobs = []
    for directory in VIDEOS_DIR.iterdir():
        if not directory.is_dir() or not _JOB_ID_RE.fullmatch(directory.name):
            continue
        try:
            job = load_job(
                directory.name,
                owner_id=owner_id,
                include_legacy=include_legacy,
            )
        except (OSError, json.JSONDecodeError, KeyError):
            continue
        jobs.append(job)
    jobs.sort(key=lambda j: j.get("created_at", ""), reverse=True)
    return jobs


def delete_job(
    job_id: str, *, owner_id: str = "", include_legacy: bool = False
) -> None:
    load_job(job_id, owner_id=owner_id, include_legacy=include_legacy)
    directory = job_dir(job_id)
    if directory.is_dir():
        shutil.rmtree(directory)


def summary(job: dict) -> dict:
    """List/detail payload without the (potentially large) transcript body."""
    return {
        key: job.get(key)
        for key in (
            "id", "title", "filename", "origin", "status", "created_at",
            "duration_s", "size_bytes", "has_video", "language", "model",
            "data_source", "notes_status", "error", "bvid", "page", "page_title",
        )
    }


def source_path(job: dict) -> Path:
    return job_dir(job["id"]) / job["source"]
