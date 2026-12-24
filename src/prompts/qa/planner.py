# Planner — loaded from planner.md
from .._loader import _load_sections

_sections = _load_sections("qa/planner.md")
PLAN_PROMPT = _sections["PLAN_PROMPT"]
SOLVE_PROMPT = _sections["SOLVE_PROMPT"]
