"""Study-note endpoints.

Notes are standalone records linked to a document only by their ``source``
field; documents are listed separately so the two layers stay independent.
"""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, Field

from src.auth.dependencies import get_current_user
from src.auth.store import User

from ..notes import document as notes_document
from ..notes import store as notes_store
from ..tenancy import tenant_key
from .deps import config, vs
from .streaming import sse_response

router = APIRouter(prefix="/api/notes", tags=["notes"])


class NoteCreatePayload(BaseModel):
    source: str = Field(min_length=1, max_length=512)
    title: str = Field(default="", max_length=120)
    requirements: str = Field(default="", max_length=4000)
    chapters: list[str] = Field(default_factory=list, max_length=500)
    target_chars: int = Field(default=0, ge=0, le=50000)
    force: bool = False


class RegeneratePayload(BaseModel):
    requirements: str | None = Field(default=None, max_length=4000)
    chapters: list[str] | None = Field(default=None, max_length=500)
    target_chars: int | None = Field(default=None, ge=0, le=50000)
    force: bool = False


class RefinePayload(BaseModel):
    instruction: str = Field(min_length=1, max_length=2000)


class NotePatchPayload(BaseModel):
    title: str | None = Field(default=None, max_length=120)
    notes: str | None = Field(default=None, max_length=200_000)


def _require_document(filename: str, owner_id: str) -> None:
    if not vs or not vs.has_document(filename, owner_id=tenant_key(owner_id)):
        raise HTTPException(404, "这个文档还没有导入知识库")


def _get_note_or_404(note_id: str, user: User) -> dict:
    note = notes_store.get(
        note_id, owner_id=user.id, include_legacy=user.is_admin
    )
    if note is None:
        raise HTTPException(404, "笔记不存在")
    return note


@router.get("")
async def list_notes(
    source: str | None = Query(default=None, max_length=512),
    user: User = Depends(get_current_user),
):
    """Note metadata (no bodies), newest first, optionally for one source."""
    return {
        "notes": notes_store.list_notes(
            source, owner_id=user.id, include_legacy=user.is_admin
        )
    }


@router.get("/documents")
async def list_documents(user: User = Depends(get_current_user)):
    """Imported documents with their chapter outline (no note relation)."""
    if not vs:
        return {"documents": []}
    scope = tenant_key(user.id)
    return {
        "documents": [
            {
                "filename": filename,
                "chapters": vs.get_document_outline(filename, owner_id=scope),
            }
            for filename in sorted(vs.get_doc_names(owner_id=scope))
        ]
    }


@router.post("")
async def create_note(
    payload: NoteCreatePayload, user: User = Depends(get_current_user)
):
    _require_document(payload.source, user.id)
    return sse_response(
        notes_document.stream_document_notes(
            payload.source,
            vs=vs,
            config=config,
            requirements=payload.requirements,
            title=payload.title,
            target_chars=payload.target_chars,
            chapters=payload.chapters,
            force=payload.force,
            owner_id=user.id,
            include_legacy=user.is_admin,
        )
    )


@router.get("/{note_id}")
async def get_note(note_id: str, user: User = Depends(get_current_user)):
    return _get_note_or_404(note_id, user)


@router.patch("/{note_id}")
async def patch_note(
    note_id: str,
    payload: NotePatchPayload,
    user: User = Depends(get_current_user),
):
    """Hand-edit a note's title/body. The digest is kept so regeneration cache
    still refers to the same generated version, exactly like refine does."""
    note = _get_note_or_404(note_id, user)
    fields: dict[str, str] = {}
    if payload.title is not None:
        title = payload.title.strip()
        if not title:
            raise HTTPException(400, "标题不能为空")
        fields["title"] = title
    if payload.notes is not None:
        body = payload.notes.strip()
        if not body:
            raise HTTPException(400, "笔记正文不能为空")
        fields["notes"] = body
    if not fields:
        return note
    record = notes_store.update(
        note_id,
        owner_id=user.id,
        include_legacy=user.is_admin,
        **fields,
    )
    if record is None:
        raise HTTPException(404, "笔记不存在")
    return record


@router.delete("/{note_id}")
async def delete_note(note_id: str, user: User = Depends(get_current_user)):
    if not notes_store.delete(
        note_id, owner_id=user.id, include_legacy=user.is_admin
    ):
        raise HTTPException(404, "笔记不存在")
    return {"deleted": note_id}


@router.post("/{note_id}/regenerate")
async def regenerate_note(
    note_id: str,
    payload: RegeneratePayload,
    user: User = Depends(get_current_user),
):
    note = _get_note_or_404(note_id, user)
    requirements = (
        payload.requirements
        if payload.requirements is not None
        else note.get("requirements") or ""
    )
    chapters = (
        payload.chapters
        if payload.chapters is not None
        else note.get("chapter_titles") or []
    )
    target_chars = (
        payload.target_chars
        if payload.target_chars is not None
        else int(note.get("target_chars") or 0)
    )
    _require_document(note.get("source") or "", user.id)
    return sse_response(
        notes_document.stream_document_notes(
            note["source"],
            vs=vs,
            config=config,
            requirements=requirements,
            title=note.get("title") or "",
            target_chars=target_chars,
            chapters=chapters,
            note_id=note_id,
            force=payload.force,
            owner_id=user.id,
            include_legacy=user.is_admin,
        )
    )


@router.post("/{note_id}/refine")
async def refine_note(
    note_id: str,
    payload: RefinePayload,
    user: User = Depends(get_current_user),
):
    _get_note_or_404(note_id, user)
    return sse_response(
        notes_document.stream_note_refine(
            note_id,
            payload.instruction,
            vs=vs,
            config=config,
            owner_id=user.id,
            include_legacy=user.is_admin,
        )
    )
