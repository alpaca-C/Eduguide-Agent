"""Video parsing endpoints — upload, transcribe, notes, playback."""

from __future__ import annotations

import os
from pathlib import Path

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile
from fastapi.responses import FileResponse

from src.auth.dependencies import get_current_user
from src.auth.store import User

from ..video import service, store
from .streaming import sse_response

router = APIRouter(prefix="/api/videos", tags=["videos"])

# Kept in sync with src/mcp_servers/local_whisper.py, which is deliberately
# standalone (run as a script) and cannot import this module.
VIDEO_EXTS = {
    ".mp4", ".avi", ".mov", ".mkv", ".flv", ".wmv", ".webm",
    ".m4v", ".mpg", ".mpeg", ".3gp", ".ogv",
}
AUDIO_EXTS = {".wav", ".mp3", ".m4a", ".aac", ".flac", ".ogg", ".opus", ".wma"}
MAX_UPLOAD_MB = int(os.getenv("VIDEO_MAX_UPLOAD_MB", "2048"))

CHUNK = 1024 * 1024


def _load_job_or_404(job_id: str, user: User) -> dict:
    try:
        return store.load_job(
            job_id, owner_id=user.id, include_legacy=user.is_admin
        )
    except (KeyError, ValueError):
        raise HTTPException(404, "视频不存在")


@router.post("/upload")
async def upload_video(
    file: UploadFile = File(...), user: User = Depends(get_current_user)
):
    """Save one uploaded video/audio file and create a job."""
    if not file.filename:
        raise HTTPException(400, "缺少文件名")
    suffix = Path(file.filename).suffix.lower()
    if suffix not in VIDEO_EXTS | AUDIO_EXTS:
        raise HTTPException(400, f"不支持的格式: {suffix}")

    job = store.create_job(file.filename, suffix, owner_id=user.id)
    dest = store.job_dir(job["id"]) / job["source"]
    total = 0
    limit = MAX_UPLOAD_MB * 1024 * 1024
    try:
        with open(dest, "wb") as out:
            while True:
                chunk = await file.read(CHUNK)
                if not chunk:
                    break
                total += len(chunk)
                if total > limit:
                    raise HTTPException(413, f"文件超过 {MAX_UPLOAD_MB} MB 上限")
                out.write(chunk)
        if total == 0:
            raise HTTPException(400, "文件为空")
    except HTTPException:
        store.delete_job(job["id"])
        raise

    job["size_bytes"] = total
    # The probe step confirms this later; setting it now avoids rendering the
    # wrong player for the few seconds before transcription starts.
    job["has_video"] = suffix in VIDEO_EXTS
    store.save_job(job)
    return store.summary(job)


@router.get("")
async def list_videos(user: User = Depends(get_current_user)):
    jobs = store.list_jobs(owner_id=user.id, include_legacy=user.is_admin)
    return {"videos": [store.summary(job) for job in jobs]}


@router.get("/{job_id}")
async def get_video(job_id: str, user: User = Depends(get_current_user)):
    job = _load_job_or_404(job_id, user)
    media_url = "" if job.get("origin") == "bilibili" else f"/api/videos/{job_id}/media"
    return {**job, "media_url": media_url}


@router.delete("/{job_id}")
async def delete_video(job_id: str, user: User = Depends(get_current_user)):
    _load_job_or_404(job_id, user)
    store.delete_job(
        job_id, owner_id=user.id, include_legacy=user.is_admin
    )
    return {"deleted": job_id}


@router.post("/{job_id}/transcribe")
async def transcribe_video(job_id: str, user: User = Depends(get_current_user)):
    _load_job_or_404(job_id, user)
    return sse_response(
        service.stream_transcribe(
            job_id,
            owner_id=user.id,
            include_legacy=user.is_admin,
        )
    )


@router.post("/{job_id}/notes")
async def generate_notes(job_id: str, user: User = Depends(get_current_user)):
    _load_job_or_404(job_id, user)
    return sse_response(
        service.stream_notes(
            job_id,
            owner_id=user.id,
            include_legacy=user.is_admin,
        )
    )


@router.get("/{job_id}/media")
async def get_media(job_id: str, user: User = Depends(get_current_user)):
    job = _load_job_or_404(job_id, user)
    path = store.source_path(job)
    if not path.is_file():
        raise HTTPException(404, "源文件已丢失")
    # FileResponse handles Range requests, which the <video> seek bar needs.
    return FileResponse(path, headers={"Cache-Control": "private, max-age=3600"})
