"""Exercise tutor system prompt — loaded from prompt.md."""
from pathlib import Path

_PROMPT_PATH = Path(__file__).resolve().parent / "prompt.md"
EXERCISE_TUTOR_PROMPT = _PROMPT_PATH.read_text(encoding="utf-8").strip()
