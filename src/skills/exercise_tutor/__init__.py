"""ExerciseTutorSkill — toggle skill for Socratic guided exercise tutoring.

Activated by frontend toggle ("举一反三" mode). Does NOT give direct answers;
guides students through exercises with step-by-step Socratic questioning.
"""

from __future__ import annotations

from .skill import ExerciseTutorSkill

__all__ = ["ExerciseTutorSkill"]
