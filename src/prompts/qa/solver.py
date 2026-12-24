# DirectSolver / SubSolver — loaded from solver.md
from .._loader import _load_sections

_sections = _load_sections("qa/solver.md")
SYNTHESIS_PROMPT = _sections["SYNTHESIS_PROMPT"]
SUB_SOLVER_SYNTHESIZE = _sections["SUB_SOLVER_SYNTHESIZE"]
