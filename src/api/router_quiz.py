"""Quiz endpoints: generation, per-question replacement/deletion, export data.

Quizzes are standalone records linked to documents by ``source``, exactly
like notes.  The generation endpoint is SSE (``progress`` / ``question`` /
``complete`` / ``error``); everything else is plain JSON.
"""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from typing import Any, Literal

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, Field

from src.auth.dependencies import get_current_user
from src.auth.store import User

from ..harness import get_hook_manager, set_request_id
from ..quiz import generator as quiz_generator
from ..quiz import quality as quiz_quality
from ..quiz import store as quiz_store
from ..tenancy import tenant_key
from .deps import config, kg, vs
from .streaming import sse_response

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/quizzes", tags=["quizzes"])

QuestionType = Literal["single", "multi", "judge", "fill", "short"]
Difficulty = Literal["mixed", "easy", "medium", "hard"]


class QuizCreatePayload(BaseModel):
    source: str = Field(min_length=1, max_length=512)
    title: str = Field(default="", max_length=120)
    requirements: str = Field(default="", max_length=4000)
    chapters: list[str] = Field(default_factory=list, max_length=500)
    count: int = Field(default=10, ge=1, le=50)
    types: list[QuestionType] = Field(
        default_factory=lambda: ["single", "judge", "fill"], max_length=5
    )
    difficulty: Difficulty = "mixed"
    force: bool = False


class QuestionEditPayload(BaseModel):
    stem: str | None = Field(default=None, max_length=2000)
    options: list[str] | None = Field(default=None, max_length=8)
    answer: list[Any] | None = None
    explanation: str | None = Field(default=None, max_length=4000)
    knowledge_point: str | None = Field(default=None, max_length=60)
    difficulty: Difficulty | None = None


class QuestionAddPayload(BaseModel):
    type: QuestionType
    stem: str = Field(min_length=1, max_length=2000)
    options: list[str] = Field(default_factory=list, max_length=8)
    answer: list[Any] = Field(default_factory=list)
    explanation: str = Field(default="", max_length=4000)
    knowledge_point: str = Field(default="", max_length=60)
    difficulty: Difficulty = "medium"


class QuizPatchPayload(BaseModel):
    title: str | None = Field(default=None, max_length=120)
    requirements: str | None = Field(default=None, max_length=4000)


class QuizRegeneratePayload(BaseModel):
    title: str | None = Field(default=None, max_length=120)
    requirements: str | None = Field(default=None, max_length=4000)
    chapters: list[str] | None = Field(default=None, max_length=500)
    count: int | None = Field(default=None, ge=1, le=50)
    types: list[QuestionType] | None = Field(default=None, max_length=5)
    difficulty: Difficulty | None = None
    force: bool = True


def _require_document(filename: str, owner_id: str) -> None:
    if not vs or not vs.has_document(filename, owner_id=tenant_key(owner_id)):
        raise HTTPException(404, "这个文档还没有导入知识库")


def _get_or_404(quiz_id: str, user: User) -> dict:
    quiz = quiz_store.get(
        quiz_id, owner_id=user.id, include_legacy=user.is_admin
    )
    if quiz is None:
        raise HTTPException(404, "题集不存在")
    return quiz


async def _quiz_stream(
    events: AsyncIterator[dict], *, route: str, question: str
) -> AsyncIterator[dict]:
    """Run quiz LLM calls inside the harness request lifecycle.

    ``begin_request`` activates the per-request counters; ``finish_request``
    flushes the quiz's calls/tokens into the same usage store as chat.  The
    SSE generator itself owns the lifecycle because the response starts
    streaming before the first model call.
    """
    rid = set_request_id()
    manager = get_hook_manager()
    manager.begin_request(rid)
    try:
        async for event in events:
            yield event
    finally:
        try:
            manager.finish_request(question=question, route=route)
        except Exception as exc:  # noqa: BLE001 - stats must not break the stream
            logger.warning("Failed to flush quiz usage: %s", exc)


MAX_QUESTIONS = 200


def _apply_edit(question: dict, payload: QuestionEditPayload) -> dict:
    """User edits are structural only; grounding is not re-checked."""
    try:
        return quiz_quality.apply_question_fields(
            question,
            stem=payload.stem,
            options=payload.options,
            answer=payload.answer,
            explanation=payload.explanation,
            knowledge_point=payload.knowledge_point,
            difficulty=payload.difficulty,
        )
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


@router.get("")
async def list_quizzes(
    source: str | None = Query(default=None, max_length=512),
    user: User = Depends(get_current_user),
):
    """Quiz metadata (no questions), newest first, optionally for one source."""
    return {
        "quizzes": quiz_store.list_quizzes(
            source, owner_id=user.id, include_legacy=user.is_admin
        )
    }


@router.get("/documents")
async def list_documents(user: User = Depends(get_current_user)):
    """Imported documents with their chapter outline (no quiz relation)."""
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
async def create_quiz(
    payload: QuizCreatePayload, user: User = Depends(get_current_user)
):
    _require_document(payload.source, user.id)
    return sse_response(
        _quiz_stream(
            quiz_generator.stream_quiz(
                payload.source,
                vs=vs,
                kg=kg,
                config=config,
                chapters=payload.chapters,
                count=payload.count,
                types=list(payload.types),
                difficulty=payload.difficulty,
                requirements=payload.requirements,
                title=payload.title,
                force=payload.force,
                owner_id=user.id,
                include_legacy=user.is_admin,
            ),
            route="quiz",
            question=f"出题：{payload.source}",
        )
    )


@router.get("/{quiz_id}")
async def get_quiz(quiz_id: str, user: User = Depends(get_current_user)):
    return _get_or_404(quiz_id, user)


@router.patch("/{quiz_id}")
async def patch_quiz(
    quiz_id: str,
    payload: QuizPatchPayload,
    user: User = Depends(get_current_user),
):
    """Rename a quiz or change the requirements note; questions are untouched."""
    quiz = _get_or_404(quiz_id, user)
    fields: dict[str, str] = {}
    if payload.title is not None:
        title = payload.title.strip()
        if not title:
            raise HTTPException(400, "标题不能为空")
        fields["title"] = title
    if payload.requirements is not None:
        fields["requirements"] = payload.requirements.strip()
    if not fields:
        return quiz
    record = quiz_store.update(
        quiz_id,
        owner_id=user.id,
        include_legacy=user.is_admin,
        **fields,
    )
    if record is None:
        raise HTTPException(404, "题集不存在")
    return record


@router.delete("/{quiz_id}")
async def delete_quiz(quiz_id: str, user: User = Depends(get_current_user)):
    if not quiz_store.delete(
        quiz_id, owner_id=user.id, include_legacy=user.is_admin
    ):
        raise HTTPException(404, "题集不存在")
    return {"deleted": quiz_id}


@router.post("/{quiz_id}/questions")
async def add_question(
    quiz_id: str,
    payload: QuestionAddPayload,
    user: User = Depends(get_current_user),
):
    """Append a hand-written question. It is not model-verified, so check=skipped."""
    quiz = _get_or_404(quiz_id, user)
    questions = [dict(q) for q in quiz.get("questions") or []]
    if len(questions) >= MAX_QUESTIONS:
        raise HTTPException(400, f"一套题最多 {MAX_QUESTIONS} 道")
    try:
        question = quiz_quality.apply_question_fields(
            {"type": payload.type},
            stem=payload.stem,
            options=payload.options,
            answer=payload.answer,
            explanation=payload.explanation,
            knowledge_point=payload.knowledge_point,
            difficulty=payload.difficulty,
        )
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    question["source"] = {"chapter": "手动添加", "pages": [], "chunk_ids": []}
    question["id"] = quiz_quality.next_question_id(questions)
    questions.append(question)
    record = quiz_store.update(
        quiz_id,
        owner_id=user.id,
        include_legacy=user.is_admin,
        questions=questions,
    )
    if record is None:
        raise HTTPException(404, "题集不存在")
    return {"quiz": record, "question": question}


@router.post("/{quiz_id}/regenerate")
async def regenerate_quiz(
    quiz_id: str,
    payload: QuizRegeneratePayload,
    user: User = Depends(get_current_user),
):
    quiz = _get_or_404(quiz_id, user)
    source = quiz.get("source") or ""
    _require_document(source, user.id)
    return sse_response(
        _quiz_stream(
            quiz_generator.stream_quiz(
                source,
                vs=vs,
                kg=kg,
                config=config,
                chapters=(
                    payload.chapters
                    if payload.chapters is not None
                    else quiz.get("chapters") or []
                ),
                count=payload.count if payload.count is not None else int(quiz.get("count") or 10),
                types=(
                    list(payload.types)
                    if payload.types is not None
                    else quiz.get("types") or None
                ),
                difficulty=payload.difficulty or quiz.get("difficulty") or "mixed",
                requirements=(
                    payload.requirements
                    if payload.requirements is not None
                    else quiz.get("requirements") or ""
                ),
                title=payload.title if payload.title is not None else quiz.get("title") or "",
                quiz_id=quiz_id,
                force=payload.force,
                owner_id=user.id,
                include_legacy=user.is_admin,
            ),
            route="quiz_regenerate",
            question=f"重新出题：{source}",
        )
    )


@router.post("/{quiz_id}/questions/{question_id}/regenerate")
async def regenerate_question(
    quiz_id: str,
    question_id: str,
    user: User = Depends(get_current_user),
):
    if not quiz_store.QUESTION_ID_RE.match(question_id):
        raise HTTPException(404, "题目不存在")
    _get_or_404(quiz_id, user)
    return sse_response(
        _quiz_stream(
            quiz_generator.stream_replace_question(
                quiz_id,
                question_id,
                vs=vs,
                kg=kg,
                config=config,
                owner_id=user.id,
                include_legacy=user.is_admin,
            ),
            route="quiz_replace",
            question=f"换题：{quiz_id}/{question_id}",
        )
    )


@router.patch("/{quiz_id}/questions/{question_id}")
async def edit_question(
    quiz_id: str,
    question_id: str,
    payload: QuestionEditPayload,
    user: User = Depends(get_current_user),
):
    quiz = _get_or_404(quiz_id, user)
    questions = [dict(q) for q in quiz.get("questions") or []]
    index = next(
        (i for i, q in enumerate(questions) if q.get("id") == question_id),
        None,
    )
    if index is None:
        raise HTTPException(404, "题目不存在")
    questions[index] = _apply_edit(questions[index], payload)
    return quiz_store.update(
        quiz_id,
        owner_id=user.id,
        include_legacy=user.is_admin,
        questions=questions,
    )


@router.delete("/{quiz_id}/questions/{question_id}")
async def delete_question(
    quiz_id: str,
    question_id: str,
    user: User = Depends(get_current_user),
):
    quiz = _get_or_404(quiz_id, user)
    questions = quiz.get("questions") or []
    remaining = [q for q in questions if q.get("id") != question_id]
    if len(remaining) == len(questions):
        raise HTTPException(404, "题目不存在")
    return quiz_store.update(
        quiz_id,
        owner_id=user.id,
        include_legacy=user.is_admin,
        questions=remaining,
    )
