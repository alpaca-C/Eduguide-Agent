"""Deterministic answer grading for quiz practice (S2).

The rules are intentionally conservative:

* ``single`` / ``multi`` / ``judge`` — compare option indices exactly
  (multi-choice is set equality; missing/extra options are reported).
* ``fill`` — compare normalized text against the accepted variants.  A miss
  is ``pending`` (待确认), never ``wrong``: fill answers are not model-verified
  and string comparison cannot know that “3NF” and “第三范式” are the same.
* ``short`` — ``ungraded``; free text is graded by the user (self-review).

A question whose answer key the generator flagged ``check="suspect"`` is
still graded, but the result carries ``suspicious=True`` so the UI can offer
a one-click override instead of silently treating the key as truth.

Everything here is pure and offline — no model calls, no storage.
"""

from __future__ import annotations

import hashlib
import re
import unicodedata

from ..knowledge.textnorm import normalize_cjk
from . import quality

STATUS_CORRECT = "correct"
STATUS_WRONG = "wrong"
STATUS_PENDING = "pending"
STATUS_UNANSWERED = "unanswered"
STATUS_UNGRADED = "ungraded"

OBJECTIVE_TYPES = ("single", "multi", "judge")
TEXT_TYPES = ("fill", "short")

_ACCEPTED_TEXT_TYPES = ("fill",)

# Answers often carry a "答：" prefix or a trailing full stop.  Those are
# presentation, not content.
_PREFIX_RE = re.compile(r"^(?:答|答案|answer)\s*[:：]\s*", re.IGNORECASE)
_EDGE_PUNCT = " \t\r\n。．.，,；;！!？?、:：\"'“”‘’（）()[]【】{}<>《》"


def normalize_text_answer(text: object) -> str:
    """Normalize a fill answer for comparison.

    NFKC folds full-width forms, all whitespace is removed (PDF text and
    hand-typed answers disagree about spaces), case is ignored, and common
    leading/trailing punctuation is dropped.
    """
    value = unicodedata.normalize("NFKC", str(text or "")).strip()
    value = _PREFIX_RE.sub("", value)
    value = normalize_cjk(value).casefold()
    return value.strip(_EDGE_PUNCT)


def _first_text(answer: object) -> str:
    if isinstance(answer, str):
        return answer.strip()
    if isinstance(answer, (list, tuple)):
        for value in answer:
            text = str(value or "").strip()
            if text:
                return text
    return ""


def _result(
    status: str,
    score: float | None,
    *,
    user: object = None,
    expected: object = None,
    missing: list[int] | None = None,
    extra: list[int] | None = None,
    suspicious: bool = False,
    message: str = "",
) -> dict:
    return {
        "status": status,
        "score": score,
        "detail": {
            "user": list(user) if isinstance(user, (list, tuple)) else ([user] if user is not None else []),
            "expected": expected if expected is not None else [],
            "missing": missing or [],
            "extra": extra or [],
            "suspicious": bool(suspicious),
            "message": message,
        },
    }


def grade_question(question: dict, answer: object) -> dict:
    """Grade one user answer against a stored question.

    Returns ``{status, score, detail}``.  ``score`` is 1.0/0.0 for graded
    answers and None when the user must confirm (pending / ungraded).
    """
    qtype = str(question.get("type") or "").strip().lower()
    suspicious = question.get("check") == "suspect"

    if qtype in OBJECTIVE_TYPES:
        options = list(question.get("options") or [])
        if qtype == "judge" and not options:
            options = ["正确", "错误"]
        expected = quality.option_indices(question.get("answer"), len(options))
        user_indices = quality.option_indices(answer, len(options))

        if not user_indices:
            return _result(
                STATUS_UNANSWERED, 0.0,
                user=answer, expected=expected, suspicious=suspicious,
                message="未作答",
            )

        missing = [i for i in expected if i not in user_indices]
        extra = [i for i in user_indices if i not in expected]
        if not missing and not extra:
            return _result(
                STATUS_CORRECT, 1.0,
                user=user_indices, expected=expected, suspicious=suspicious,
                message="回答正确",
            )
        return _result(
            STATUS_WRONG, 0.0,
            user=user_indices, expected=expected,
            missing=missing, extra=extra, suspicious=suspicious,
            message="回答错误",
        )

    if qtype in TEXT_TYPES:
        text = _first_text(answer)
        accepted = [str(value) for value in (question.get("answer") or []) if str(value).strip()]
        if not text:
            return _result(
                STATUS_UNANSWERED, 0.0,
                user=answer, expected=accepted, suspicious=suspicious,
                message="未作答",
            )

        if qtype in _ACCEPTED_TEXT_TYPES:
            normalized = normalize_text_answer(text)
            matches = {normalize_text_answer(value) for value in accepted}
            if normalized in matches:
                return _result(
                    STATUS_CORRECT, 1.0,
                    user=[text], expected=accepted, suspicious=suspicious,
                    message="回答正确",
                )
            return _result(
                STATUS_PENDING, None,
                user=[text], expected=accepted, suspicious=suspicious,
                message="未命中可接受答案，请确认",
            )

        # short — free text needs a semantic judge; the user self-reviews.
        return _result(
            STATUS_UNGRADED, None,
            user=[text], expected=accepted, suspicious=suspicious,
            message="简答题请自评",
        )

    return _result(
        STATUS_UNGRADED, None,
        user=answer, suspicious=suspicious,
        message="未知题型，请自评",
    )


def question_key(question: dict, source: str = "") -> str:
    """Stable identity for the mistake book.

    Regenerating a quiz assigns new ``qNN`` ids and editing an explanation
    leaves the item unchanged; both must not split one mistake into several
    entries.  The key is therefore (source document, type, normalized stem) —
    not the quiz/question id, and not the answer (the answer key can be fixed
    after a mistake is recorded).
    """
    stem = normalize_cjk(question.get("stem") or "").casefold()
    qtype = str(question.get("type") or "").strip().lower()
    raw = "\x00".join((str(source or ""), qtype, stem))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def is_objective(qtype: str) -> bool:
    return str(qtype or "").strip().lower() in OBJECTIVE_TYPES
