"""Prompt loader — read .md files and extract named sections.

Two modes:

1. **Single section** (most prompts):
   ``_load("qa/solver.md")`` → reads the whole file as one string.

2. **Multi section** (files with multiple prompts):
   ``_load_sections("qa/solver.md")`` → returns a dict of {section_name: content}
   using ``# section_name`` markdown headers as delimiters.
"""

from __future__ import annotations

import re
from pathlib import Path

_PROMPTS_DIR = Path(__file__).resolve().parent


def _read(rel_path: str) -> str:
    """Read a .md file relative to the prompts directory."""
    path = _PROMPTS_DIR / rel_path
    if not path.exists():
        raise FileNotFoundError(f"Prompt file not found: {path}")
    return path.read_text(encoding="utf-8").strip()


def _load(rel_path: str) -> str:
    """Load a .md file as a single prompt string."""
    return _read(rel_path)


def _load_sections(rel_path: str) -> dict[str, str]:
    """Load a .md file split by ``# section_name`` headers.

    Returns ``{section_name: content}`` where content is the text
    between the ``# section_name`` header and the next header.

    Example .md file::

        # THINK_PROMPT
        你是答疑老师。回答学生问题...

        # SYNTHESIS_PROMPT
        你是答疑老师。基于搜索到的资料...

    Returns::

        {"THINK_PROMPT": "你是答疑老师。回答学生问题...",
         "SYNTHESIS_PROMPT": "你是答疑老师。基于搜索到的资料..."}
    """
    text = _read(rel_path)
    sections: dict[str, str] = {}
    current_name = ""
    current_lines: list[str] = []

    for line in text.split("\n"):
        m = re.match(r"^#\s+(\w+)\s*$", line)
        if m:
            if current_name and current_lines:
                sections[current_name] = "\n".join(current_lines).strip()
            current_name = m.group(1)
            current_lines = []
        else:
            current_lines.append(line)

    if current_name and current_lines:
        sections[current_name] = "\n".join(current_lines).strip()

    return sections
