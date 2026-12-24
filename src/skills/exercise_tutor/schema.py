"""Input schema for the exercise_tutor skill.

Replaces the bare dict previously passed via SkillInput.params.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class ExerciseTutorParams:
    """Parameters consumed by ExerciseTutorSkill.execute()."""

    doc_filter: set[str] | None = None
    """Limit RAG search to specific document IDs."""

    chat_history: list = field(default_factory=list)
    """Raw chat message history from the frontend."""

    history_ctx: str = ""
    """Pre-formatted chat history string (set by Supervisor from memory)."""

    attachment_context: str = ""
    """Session-scoped attachment evidence (working memory only)."""
