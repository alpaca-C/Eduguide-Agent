"""Input schema for the problem_solve skill.

Replaces the bare dict previously passed via SkillInput.params.
Callers (API layer, frontend) can read this to know what to pass.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class ProblemSolveParams:
    """Parameters consumed by ProblemSolveSkill.execute().

    All fields are optional — sensible defaults are applied in execute().
    """

    doc_filter: set[str] | None = None
    """Limit RAG search to specific document IDs."""

    tutor_mode: bool = False
    """Whether the Socratic exercise tutor is active (set by Supervisor)."""

    chat_history: list = field(default_factory=list)
    """Raw chat message history from the frontend."""

    session_id: str = ""
    """Session identifier — injected by Supervisor before execution."""

    user_id: str = ""
    """User identifier — extracted by Supervisor from input.params."""

    attachments: list = field(default_factory=list)
    """Session-scoped attachment metadata (working memory, never persisted)."""

    attachment_context: str = ""
    """Pre-built attachment evidence block injected into the QA prompt."""
