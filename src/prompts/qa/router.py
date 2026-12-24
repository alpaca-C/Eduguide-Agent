# QuestionRouter — loaded from router.md
from .._loader import _load_sections

_sections = _load_sections("qa/router.md")
SYSTEM_PROMPT = _sections["SYSTEM_PROMPT"]
ROUTER_PROMPT = _sections["ROUTER_PROMPT"]
