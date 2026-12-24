"""Lenient JSON decoding for LLM output that contains LaTeX.

Models routinely put a single backslash in front of LaTeX commands inside a
JSON string (``"answer": "\\frac{1}{2}"``). Plain ``json.loads`` either rejects
the document (``\\sqrt``) or silently turns ``\\frac`` into a form-feed + ``rac``
because ``\\f`` is a valid JSON escape. Both outcomes corrupt math answers.

This module repairs only the string values; object structure still has to be
valid JSON.
"""

from __future__ import annotations

import json
from typing import Any

# Control characters produced by JSON's single-letter escapes. When one of
# these is followed by the rest of a LaTeX command, the model almost certainly
# meant a backslash, not whitespace.
# The escape letter itself is consumed by json.loads (\f + "rac" becomes
# \x0crac), so the table stores full command names and restores them from
# ``control + command[1:]``.
_CONTROL_COMMANDS: dict[str, tuple[str, ...]] = {
    "\x0c": ("frac", "fbox", "forall", "flat"),
    "\x08": (
        "boxed", "beta", "begin", "bar", "because", "binom", "big",
        "bigl", "bigr", "bullet", "backslash",
    ),
    "\t": (
        "theta", "times", "tan", "text", "tfrac", "tau", "to", "top",
        "triangle", "therefore", "thinspace",
    ),
    "\r": (
        "right", "rho", "rightarrow", "rightharpoonup", "rangle",
        "rceil", "rfloor",
    ),
    "\n": ("nabla", "neq", "not", "nleq", "ngeq", "notin"),
}


def _restore_latex(value: Any) -> Any:
    if isinstance(value, str):
        for control, commands in _CONTROL_COMMANDS.items():
            for command in sorted(commands, key=len, reverse=True):
                value = value.replace(control + command[1:], "\\" + command)
        return value
    if isinstance(value, dict):
        return {key: _restore_latex(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_restore_latex(item) for item in value]
    return value


_VALID_SIMPLE_ESCAPES = frozenset('\\"/bfnrt')
_HEX_DIGITS = frozenset("0123456789abcdefABCDEF")


def _escape_invalid_backslashes(chunk: str) -> str:
    """Turn ``\\sqrt`` into ``\\\\sqrt`` while leaving valid escapes alone.

    A plain ``re.sub`` cannot do this: in ``\\[`` (an escaped backslash followed
    by a bracket) it sees the second backslash as the start of a new escape and
    produces ``\\\\\\[`` — three backslashes, which JSON rejects. Escapes must be
    consumed as pairs, left to right.
    """
    out: list[str] = []
    i = 0
    n = len(chunk)
    while i < n:
        ch = chunk[i]
        if ch != "\\":
            out.append(ch)
            i += 1
            continue
        if i + 1 >= n:
            out.append("\\\\")
            i += 1
            continue
        nxt = chunk[i + 1]
        if nxt in _VALID_SIMPLE_ESCAPES:
            out.append(ch)
            out.append(nxt)
            i += 2
            continue
        if nxt == "u" and i + 6 <= n and all(
            digit in _HEX_DIGITS for digit in chunk[i + 2:i + 6]
        ):
            out.append(chunk[i:i + 6])
            i += 6
            continue
        # Invalid escape (\sqrt, \%, \(, \underbrace): keep the backslash
        # literal by doubling it, then continue after the following character.
        out.append("\\\\")
        out.append(nxt)
        i += 2
    return "".join(out)


def json_loads_lenient(chunk: str) -> Any:
    """Decode a JSON object/array from an LLM, tolerating LaTeX backslashes."""
    try:
        data = json.loads(chunk, strict=False)
    except json.JSONDecodeError:
        data = json.loads(_escape_invalid_backslashes(chunk), strict=False)
    return _restore_latex(data)


def extract_json_object(text: str) -> dict | None:
    """Find the last parsable JSON object in surrounded-by-prose model output.

    A greedy ``\\{.*\\}`` can swallow trailing prose or a second object and then
    fail on a backslash that was never part of the JSON. A brace-balanced scan
    keeps the object boundaries honest.
    """
    starts = [i for i, ch in enumerate(text or "") if ch == "{"]
    last: dict | None = None
    for start in starts:
        depth = 0
        in_string = False
        escaped = False
        for i in range(start, len(text)):
            ch = text[i]
            if in_string:
                if escaped:
                    escaped = False
                elif ch == "\\":
                    escaped = True
                elif ch == '"':
                    in_string = False
                continue
            if ch == '"':
                in_string = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    try:
                        parsed = json_loads_lenient(text[start:i + 1])
                    except json.JSONDecodeError:
                        break
                    if isinstance(parsed, dict) and (
                        "verdict" in parsed or "final_answer" in parsed
                    ):
                        last = parsed
                    break
    return last
