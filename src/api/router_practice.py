"""Practice endpoints: grade a submitted quiz and maintain the mistake book.

Grading is deterministic and model-free (see :mod:`src.quiz.grading`).
Attempts and mistakes live in ``storage/practice.db`` (see
:mod:`src.quiz.practice`) so they survive quiz regeneration or deletion.
"""

from __future__ import annotations

import re
from collections import Counter
from typing import Any, Literal

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, Field

from src.auth.dependencies import get_current_user
from src.auth.store import User

from ..quiz import practice as practice_store
from ..quiz import store as quiz_store

router = APIRouter(prefix="/api/practice", tags=["practice"])

MISTAKE_KEY_RE = re.compile(r"^[0-9a-f]{16}$")

MistakeStatus = Literal["learning", "mastered", "all"]
Verdict = Literal["correct", "wrong"]


class PracticeAnswerItem(BaseModel):
    question_id: str = Field(min_length=1, max_length=32)
    answer: list[Any] = Field(default_factory=list, max_length=16)
    duration_ms: int = Field(default=0, ge=0, le=86_400_000)


class PracticeSubmitPayload(BaseModel):
    quiz_id: str = Field(min_length=1, max_length=32)
    answers: list[PracticeAnswerItem] = Field(default_factory=list, max_length=500)


class VerdictPayload(BaseModel):
    result: Verdict


class MistakeRedoPayload(BaseModel):
    answer: list[Any] = Field(default_factory=list, max_length=16)
    duration_ms: int = Field(default=0, ge=0, le=86_400_000)


def _require_quiz(quiz_id: str, user: User) -> dict:
    quiz = quiz_store.get(
        quiz_id, owner_id=user.id, include_legacy=user.is_admin
    )
    if quiz is None:
        raise HTTPException(404, "题集不存在")
    return quiz


def _require_key(question_key: str) -> str:
    if not MISTAKE_KEY_RE.match(question_key):
        raise HTTPException(404, "错题不存在")
    return question_key


@router.post("/attempts")
async def submit_attempts(
    payload: PracticeSubmitPayload, user: User = Depends(get_current_user)
):
    """Grade a batch of answers and return one verdict per question.

    Unknown question ids (deleted while the page was open) are reported
    per item instead of failing the whole submission.
    """
    quiz = _require_quiz(payload.quiz_id, user)
    questions = {
        str(question.get("id") or ""): question
        for question in quiz.get("questions") or []
    }

    results: list[dict] = []
    summary: Counter[str] = Counter()
    seen: set[str] = set()
    for item in payload.answers:
        if item.question_id in seen:
            continue
        seen.add(item.question_id)

        question = questions.get(item.question_id)
        if question is None:
            results.append({
                "question_id": item.question_id,
                "error": "题目不存在",
            })
            continue

        result = practice_store.record_attempt(
            quiz_id=payload.quiz_id,
            quiz_title=quiz.get("title") or "",
            source=quiz.get("source") or "",
            question=question,
            user_answer=item.answer,
            duration_ms=item.duration_ms,
            owner_id=user.id,
        )
        results.append(result)
        summary[result["status"]] += 1

    return {
        "quiz_id": payload.quiz_id,
        "results": results,
        "summary": dict(summary),
    }


@router.post("/attempts/{attempt_id}/review")
async def review_attempt(
    attempt_id: int,
    payload: VerdictPayload,
    user: User = Depends(get_current_user),
):
    """Confirm a ``pending`` / ``ungraded`` answer, or flip a graded one."""
    result = practice_store.review_attempt(
        attempt_id,
        payload.result,
        owner_id=user.id,
        include_legacy=user.is_admin,
    )
    if result is None:
        raise HTTPException(404, "作答记录不存在")
    return result


@router.get("/mistakes")
async def list_mistakes(
    status: MistakeStatus = Query(default="learning"),
    source: str | None = Query(default=None, max_length=512),
    user: User = Depends(get_current_user),
):
    """Mistakes plus ``{learning, mastered, total}`` counts."""
    return practice_store.list_mistakes(
        status=status,
        source=source,
        owner_id=user.id,
        include_legacy=user.is_admin,
    )


@router.post("/mistakes/{question_key}/review")
async def review_mistake(
    question_key: str,
    payload: VerdictPayload,
    user: User = Depends(get_current_user),
):
    """Manual action from the mistake book (no specific attempt to amend)."""
    _require_key(question_key)
    mistake = practice_store.review_mistake(
        question_key,
        payload.result,
        owner_id=user.id,
        include_legacy=user.is_admin,
    )
    if mistake is None:
        raise HTTPException(404, "错题不存在")
    return {"question_key": question_key, "mistake": mistake}


@router.post("/mistakes/{question_key}/redo")
async def redo_mistake(
    question_key: str,
    payload: MistakeRedoPayload,
    user: User = Depends(get_current_user),
):
    """Answer a mistake-book item again using its stored snapshot."""
    _require_key(question_key)
    result = practice_store.redo_mistake(
        question_key,
        payload.answer,
        payload.duration_ms,
        owner_id=user.id,
        include_legacy=user.is_admin,
    )
    if result is None:
        raise HTTPException(404, "错题不存在")
    return result


@router.delete("/mistakes/{question_key}")
async def delete_mistake(
    question_key: str, user: User = Depends(get_current_user)
):
    """Remove an item from the mistake book (history attempts are kept)."""
    _require_key(question_key)
    if not practice_store.delete_mistake(
        question_key, owner_id=user.id, include_legacy=user.is_admin
    ):
        raise HTTPException(404, "错题不存在")
    return {"deleted": question_key}
