"""File management endpoints — upload, list, delete documents.

Every operation is scoped to the authenticated user: files live in
``uploads/<owner_id>/`` and the in-memory index uses owner-scoped keys, so two
users may upload documents with the same name without seeing each other.
"""

from __future__ import annotations

import asyncio
import logging
import shutil
from pathlib import Path

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile

from src.auth.dependencies import get_current_user
from src.auth.store import User

from .deps import (
    UPLOAD_DIR,  # re-exported for tests/back-compat
    chapter_cache_items,
    chapter_cache_pop,
    kg,
    list_uploaded,
    register_upload,
    remove_uploaded,
    safe_filename,
    tenant_key,
    upload_dir_for,
    uploaded_files,  # noqa: F401 — test patch target
    uploaded_path,
    vs,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/files", tags=["files"])


def _purge_document_index(filename: str, owner_id: str) -> int:
    """Drop every derived artifact of ``filename`` and return concepts removed.

    Deleting only the file on disk leaves its chunks searchable, so a
    "deleted" document keeps answering questions and keeps feeding the
    knowledge graph. Everything downstream of the file goes first: vector
    index (Chroma + BM25), concepts/relations, chapter summaries, and the
    in-memory chapter cache.
    """
    scoped_owner = tenant_key(owner_id)

    if vs:
        vs.remove_document(filename, owner_id=scoped_owner)

    concepts_removed = (
        kg.remove_by_doc(filename, owner_id=scoped_owner) if kg else 0
    )

    # Chapter summaries describe chunks that are about to disappear.
    try:
        from ..knowledge.chapter_summaries import get_store
        get_store().delete_doc(filename, owner_id=scoped_owner)
    except Exception as e:
        logger.warning("[FILES] summary cache cleanup failed for '%s': %s", filename, e)

    stale = 0
    for label, info in list(chapter_cache_items(owner_id)):
        if info.get("filename") == filename or label.startswith(f"[{filename}] "):
            chapter_cache_pop(owner_id, label)
            stale += 1

    logger.info(
        "[FILES] purged index for '%s' (owner=%s): %d concepts, %d chapter entries",
        filename, scoped_owner or "legacy", concepts_removed, stale,
    )
    return concepts_removed


def _write_upload(owner_id: str, filename: str, upload: UploadFile) -> str:
    dest = upload_dir_for(owner_id) / filename
    with open(dest, "wb") as buffer:
        shutil.copyfileobj(upload.file, buffer)
    return str(dest)


@router.post("/upload")
async def upload_files(
    files: list[UploadFile] = File(...),
    user: User = Depends(get_current_user),
):
    """Upload one or more document files into this user's namespace."""
    saved = []
    for f in files:
        name = safe_filename(f.filename or "")
        if not name:
            raise HTTPException(400, f"Invalid filename: {f.filename!r}")
        suffix = Path(name).suffix.lower()
        if suffix not in (".pdf", ".txt", ".md", ".docx", ".pptx"):
            raise HTTPException(400, f"Unsupported format: {suffix}")
        dest = await asyncio.to_thread(_write_upload, user.id, name, f)
        register_upload(user.id, name, dest)
        saved.append(name)
    return {"uploaded": saved, "total": len(saved)}


@router.get("/list")
async def list_files(user: User = Depends(get_current_user)):
    """List this user's uploaded files (synced with disk)."""
    return {"files": list_uploaded(user.id)}


@router.delete("/{filename}")
async def delete_file(filename: str, user: User = Depends(get_current_user)):
    """Delete an uploaded file together with everything indexed from it."""
    name = safe_filename(filename)
    if not name:
        raise HTTPException(400, "Invalid filename")

    filepath = uploaded_path(user.id, name)
    if not filepath:
        raise HTTPException(404, "File not found")

    # Purge before touching the file: if the index cleanup fails, the file
    # stays visible and the user can retry. A leftover file is recoverable;
    # a "deleted" document that still answers questions is not.
    concepts_removed = await asyncio.to_thread(
        _purge_document_index, name, user.id,
    )

    remove_uploaded(user.id, name)
    try:
        Path(filepath).unlink(missing_ok=True)
    except Exception as e:
        logger.warning("Failed to delete file on disk: %s", e)
    # Also check the owner upload dir for duplicates
    alt_path = upload_dir_for(user.id, create=False) / name
    try:
        alt_path.unlink(missing_ok=True)
    except Exception as e:
        logger.debug("Failed to delete alt file %s: %s", alt_path, e)
    return {
        "deleted": name,
        "concepts_removed": concepts_removed,
        "remaining": list_uploaded(user.id),
    }
