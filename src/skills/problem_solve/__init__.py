"""ProblemSolveSkill — default skill wrapping the full QA pipeline.

Supervisor routes here when no toggle is active and no skill is
explicitly specified. Internally delegates to QASystem.answer().
"""

from __future__ import annotations

from .skill import ProblemSolveSkill

__all__ = ["ProblemSolveSkill"]
