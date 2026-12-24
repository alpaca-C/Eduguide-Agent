"""Answer extraction and deterministic grading for math evaluation.

The grader is deliberately boring: extract the final answer, then compare it
with ``exact`` → ``numeric`` → ``sympy`` → normalized-string, in that order.
No LLM judge is involved, so a score is reproducible and cheap to audit.

Public benchmarks put the final answer in different places:
  - GSM8K:   ``... #### 42``
  - MATH:    ``\\boxed{\\frac{1}{2}}``
  - AIME:    a bare integer (often already isolated in the dataset field)
  - CMATH / SciBench: ``答案：...`` / a short final line

``extract_prediction`` handles all of these; ``grade_answer`` then decides
whether two extracted strings mean the same thing.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Optional

# ── Extraction ──────────────────────────────────────────────────────


def _last_boxed(text: str) -> Optional[str]:
    """Return the content of the last ``\\boxed{...}`` (balanced braces)."""
    for command in ("\\boxed{", "\\fbox{"):
        start = text.rfind(command)
        if start < 0:
            continue
        i = start + len(command)
        depth = 1
        out: list[str] = []
        while i < len(text):
            ch = text[i]
            if ch == "{":
                depth += 1
                out.append(ch)
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return "".join(out).strip()
                out.append(ch)
            else:
                out.append(ch)
            i += 1
    return None


_MARKER_RE = re.compile(
    r"(?:最终答案|最终结果|答案|答)\s*(?:(?:是|为)\s*[:：]?|[:：])\s*(.+)"
    r"|(?:final\s+answer|the\s+answer\s+is)\s*[:：]?\s*(.+)",
    re.IGNORECASE,
)


def _from_marker(text: str) -> Optional[str]:
    matches = list(_MARKER_RE.finditer(text))
    if not matches:
        return None
    last = matches[-1]
    value = (last.group(1) or last.group(2) or "").strip()
    # A marker usually ends at the line break; keep the whole line when the
    # answer itself spans a formula, but drop a trailing explanation sentence.
    value = value.split("\n", 1)[0].strip()
    value = value.strip("。；;，,")
    return value or None


_LATEX_DELIMITER_LINES = {"\\[", "\\]", "\\(", "\\)", "$$", "$"}


def _last_nonempty_line(text: str) -> str:
    for line in reversed(text.splitlines()):
        line = line.strip()
        # A display-math block often ends with a bare "\]" line. It carries no
        # answer, and returning it destroys otherwise correct extraction.
        if line and line not in _LATEX_DELIMITER_LINES:
            return line
    return text.strip()


_INLINE_MATH_RE = re.compile(r"\\\((.+?)\\\)|\$(.+?)\$|\\\[(.+?)\\\]", re.S)


def _inline_math_segments(text: str) -> list[str]:
    """Return the contents of inline/display-math delimiters in *text*."""
    segments: list[str] = []
    for match in _INLINE_MATH_RE.finditer(text or ""):
        value = (match.group(1) or match.group(2) or match.group(3) or "").strip()
        if value:
            segments.append(value)
    return segments


def extract_prediction(text: str, dataset: str = "") -> str:
    """Pull the final answer out of a model response or gold field.

    The order is intentionally dataset-aware: GSM8K's ``####`` marker is the
    ground truth even if the explanation also contains a boxed expression.
    """
    text = (text or "").strip()
    if not text:
        return ""
    ds = (dataset or "").lower()

    if "gsm8k" in ds or "####" in text:
        matches = list(re.finditer(r"####\s*(.+)", text))
        if matches:
            return matches[-1].group(1).strip().split("\n", 1)[0].strip()

    boxed = _last_boxed(text)
    if boxed and ("math" in ds or "aime" in ds or "cmath" in ds or "boxed" in text):
        return boxed

    marked = _from_marker(text)
    if marked:
        return marked

    if boxed:
        return boxed

    # Bare gold answers ("42", "\\frac{1}{2}") should not be mangled.
    if "\n" not in text or len(text) <= 160:
        return text.strip().strip("。；;，,")
    return _last_nonempty_line(text).strip("。；;，,")


# ── Normalization ───────────────────────────────────────────────────


def _latex_to_plain(s: str) -> str:
    """Best-effort LaTeX → plain expression conversion.

    This is not a TeX parser. It covers the constructs that appear in final
    answers of GSM8K/MATH/AIME/CMATH; anything more exotic falls through to
    string comparison rather than crashing the run.
    """
    # Remove the LaTeX spacing command "\ " before stripping whitespace: a
    # trailing "\ " would otherwise become a dangling backslash. A matrix row
    # separator ("\\ ") must survive, so skip a backslash preceded by another.
    s = re.sub(r"(?<!\\)\\ ", "", s or "")
    s = s.strip()
    s = s.strip("$").strip()
    s = s.replace("\\left", "").replace("\\right", "")
    s = s.replace("\\(", "").replace("\\)", "")
    s = s.replace("\\[", "").replace("\\]", "")
    s = s.replace("\\displaystyle", "").replace("\\!", "").replace("\\,", "")
    s = s.replace("\\;", "")
    s = s.replace("\\$", "$")
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    s = s.replace("\\cdot", "*").replace("\\times", "*").replace("\\div", "/")
    s = s.replace("\\approx", "≈")
    s = s.replace("\\pi", "pi").replace("\\infty", "oo")
    s = s.replace("\\%", "%")
    s = s.replace("−", "-").replace("–", "-")
    s = s.replace("×", "*").replace("÷", "/")
    # ^{...} needs a closing paren; removing the brace later would otherwise
    # leave an unbalanced exponent such as 10**(-4.
    s = re.sub(r"\^\{([^{}]*)\}", r"**(\1)", s)
    s = s.replace("^", "**")

    # Roots must be expanded before fractions: in \frac{\sqrt{3}}{3} the
    # numerator still has braces, so the innermost-first fraction regex cannot
    # match until the root is gone.
    sqrt_braced = re.compile(r"\\sqrt\{([^{}]*)\}")
    sqrt_bare = re.compile(r"\\sqrt\s*([A-Za-z0-9])")

    def _expand_sqrt(expr: str) -> str:
        for _ in range(4):
            new = sqrt_braced.sub(r"sqrt(\1)", expr)
            if new == expr:
                break
            expr = new
        return sqrt_bare.sub(r"sqrt(\1)", expr)

    s = _expand_sqrt(s)

    # \frac{a}{b} -> ((a)/(b)), innermost first. Nested fractions are rare in
    # final answers, but the loop handles one level of nesting safely.
    frac = re.compile(r"\\frac\{([^{}]*)\}\{([^{}]*)\}")
    for _ in range(4):
        new = frac.sub(r"((\1)/(\2))", s)
        if new == s:
            break
        s = new

    # TeX also accepts a single token as a fraction argument: \frac12,
    # \frac 59, and one-sided forms such as \frac1{2} or \frac{1}2. These are
    # common in model output even though \frac{..}{..} is the canonical form.
    s = re.sub(
        r"\\frac\s*([A-Za-z0-9])\s*\{([^{}]*)\}", r"((\1)/(\2))", s,
    )
    s = re.sub(
        r"\\frac\{([^{}]*)\}\s*([A-Za-z0-9])", r"((\1)/(\2))", s,
    )
    s = re.sub(
        r"\\frac\s*([A-Za-z0-9])\s*([A-Za-z0-9])", r"((\1)/(\2))", s,
    )

    # A fraction inside a root becomes parens, so expand roots once more.
    s = _expand_sqrt(s)

    # Remaining \text{cm} → cm, then drop braces.
    s = re.sub(r"\\text\{([^{}]*)\}", r"\1", s)
    s = s.replace("{", "").replace("}", "")
    return s.strip()


def _normalize_string(s: str) -> str:
    s = _latex_to_plain(s).casefold()
    s = re.sub(r"\s+", "", s)
    s = s.replace("，", ",").replace("。", ".")
    s = s.strip("。；;，,：:!?！？\"'`")
    return s


def _strip_outer_parens(s: str) -> str:
    """Remove parentheses that wrap the whole expression, e.g. ((1)/(2))."""
    s = s.strip()
    while s.startswith("(") and s.endswith(")"):
        depth = 0
        wraps = True
        for i, ch in enumerate(s):
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0 and i != len(s) - 1:
                    wraps = False
                    break
        if not wraps or depth != 0:
            break
        s = s[1:-1].strip()
    return s


def _parse_fraction(s: str) -> Optional[float]:
    s = _strip_outer_parens(s).replace(",", "").strip()
    m = re.fullmatch(
        r"\(?([-+]?(?:\d+(?:\.\d*)?|\.\d+))\)?\s*/\s*"
        r"\(?([-+]?(?:\d+(?:\.\d*)?|\.\d+))\)?",
        s,
    )
    if m:
        denom = float(m.group(2))
        if denom != 0:
            return float(m.group(1)) / denom
        return None
    m = re.fullmatch(r"([-+]?\d+)\s+(\d+)\s*/\s*(\d+)", s)
    if m:
        denom = float(m.group(3))
        if denom != 0:
            return float(m.group(1)) + float(m.group(2)) / denom
    return None


_NUMBER_RE = re.compile(
    r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?",
)

_ANSWER_WORD_RE = re.compile(
    r"(?:最终答案|答案|答|final\s+answer|answer)\s*(?:是|为|[:：])?\s*",
    re.IGNORECASE,
)

# "160 分钟，即 2 小时 40 分钟" — the comma+connector introduces a restatement
# of the same answer in other units. Only truncate when the part before the
# connector ends in a number+unit; a generic "，即" is ordinary prose
# ("利润 = 本金 × 增长率，即 ...") and truncating there loses the answer.
_RESTATEMENT_RE = re.compile(
    r"^(?P<primary>.*?[*_]*\d[\d,]*(?:\.\d+)?\s*"
    r"(?:毫秒|秒钟|秒|分钟|小时|天|周|个月|年|千米|公里|厘米|毫米|米|"
    r"千克|公斤|克|毫升|升|"
    r"milliseconds?|seconds?|minutes?|hours?|days?|weeks?|months?|years?|"
    r"kilometers?|meters?|centimeters?|millimeters?|kilograms?|grams?|"
    r"milliliters?|liters?|cm|mm|km|kg|ml|kg)[*_]*)"
    r"\s*(?:[，,]\s*(?:即|也就是|相当于|which\s+is|i\.e\.)|[=＝])",
    re.IGNORECASE,
)


def _strip_restatement(s: str) -> str:
    match = _RESTATEMENT_RE.match(s or "")
    if not match:
        return s
    primary = match.group("primary")
    # "4 小时=8 厘米" is a computation step inside a sentence, not a unit
    # restatement of one answer. A genuine restatement names a single value
    # before the connector ("160 分钟=2 小时 40 分钟"). Requiring one number on
    # the left keeps the final answer of a prose line from being cut away.
    if len(_NUMBER_RE.findall(primary)) != 1:
        return s
    return primary


_PAREN_TAIL_RE = re.compile(
    r"(?P<prefix>.*?)\s*[（(](?P<content>[^（）()]*)[）)]\s*[。.；;]?\s*$"
)


def _strip_parenthetical_tail(s: str) -> str:
    """Drop "160分钟（2小时40分钟）" down to "160分钟"."""
    match = _PAREN_TAIL_RE.match(s or "")
    if not match:
        return s
    # "\(4\)" is an inline-math delimiter, not a parenthetical restatement.
    # Stripping it would hide the final answer behind the preceding 64.
    content_start = match.start("content")
    if content_start >= 2 and s[content_start - 2:content_start] == "\\(":
        return s
    content = match.group("content") or ""
    # "... 且 (m+n=116)。" ends in a formula, not a unit restatement; stripping
    # it would leave the intermediate 115 as the answer.
    if "=" in content or "＝" in content:
        return s
    prefix = match.group("prefix").strip()
    return prefix or s

# A verification paragraph often contains derived numbers ("check:
# 15+25+20=60") that must not become the final answer. Trailing "说明/注意/
# 关键点" notes have the same problem. A block starts at a heading line and runs
# to the next blank line, so an answer written after the block (e.g.
# "因此，需要 13 年") is still eligible.
_VERIFICATION_HEADER_RE = re.compile(
    r"^\s*(?:\d+[.、)]\s*)?(?:\*\*)?"
    r"(?:验算|检验|验证|检查|核对|复查|校验|说明|备注|补充|注意|提示|"
    r"关键点|易错点|常见错误|错误|注\s*[：:]|check|verification)",
    re.IGNORECASE,
)

# A verification clause can also sit at the end of an answer line rather than
# in its own paragraph: "... 9 个顾客。检验：1500*15=22500 ...". Cut it off so
# the check numbers do not become the final answer.
_INLINE_VERIFICATION_RE = re.compile(
    r"(?:验算|检验|验证|检查|核对|复查|校验|说明|备注)\s*[：:]"
)

# A closing interpretation paragraph may restate the result as an interval
# ("... 落在 [52.761, 54.453] 内，注意 ..."). That line is not the answer;
# the display equation above it is. Skip it when walking bottom-up.
_INTERVAL_RESTATEMENT_RE = re.compile(
    r"\[\s*[-+]?\d+(?:\.\d+)?\s*,\s*[-+]?\d+(?:\.\d+)?\s*\]"
)

# Mixed numbers in already-converted plain text:
#   137((1)/(2))  ← 137\frac{1}{2}
#   1 4/5         ← plain mixed number
_MIXED_NUMBER_RE = re.compile(
    r"([-+]?\d+)(?!\d)\s*(?:\(\((\d+)\)/\((\d+)\)\)|(\d+)\s*/\s*(\d+))"
)

_FRACTION_RE = re.compile(
    r"\(\(([-+]?\d+)\)/\((\d+)\)\)|([-+]?\d+)\s*/\s*(\d+)"
)

# Base notation such as 4343_6 (decimal 999). Only a compact token counts, so
# underscore text elsewhere cannot trigger it.
_BASE_NUMBER_RE = re.compile(r"([0-9A-Za-z]+)_\{?(\d{1,2})\}?")

# "水平渐近线为 y=\frac{4}{3}。低次项..." — the fraction is the answer even
# though an explanation follows it.
_ANSWER_FRACTION_RE = re.compile(
    r"(?:为|是)\s*(?:[A-Za-z]\s*=\s*)?\(\(([-+]?\d+)\)/\((\d+)\)\)"
)


def _parse_base_number(value: str) -> Optional[float]:
    match = _BASE_NUMBER_RE.fullmatch((value or "").strip())
    if not match:
        return None
    digits, base = match.group(1), int(match.group(2))
    if not 2 <= base <= 36:
        return None
    try:
        return float(int(digits, base))
    except ValueError:
        return None

# A numeric answer may carry a unit ("24 cm"), currency, or a percent sign.
# It may not be an expression: "\frac{\pi}{2}" contains one digit but is not
# the number 2. The full-match is what makes that distinction.
_NUMERIC_VALUE_RE = re.compile(
    r"^\s*"
    r"(?P<currency>[$€£¥])?\s*"
    r"(?P<num>[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?)"
    r"\s*(?P<pct>%)?"
    r"\s*(?P<unit>[A-Za-z]{0,12}|[一-鿿]{0,6})?"
    r"\s*[。.,;；]?\s*$"
)

# A trailing token that changes the value is not a unit. Without this,
# "2 pi" would parse as 2 and "\pi/2" would parse as 2.
_MATH_UNITS = {
    "pi", "e", "i", "x", "y", "z", "n", "k", "t", "a", "b", "c",
    "sqrt", "frac", "sin", "cos", "tan", "cot", "sec", "csc",
    "log", "ln", "exp", "lim", "max", "min", "inf", "infty",
}


def parse_numeric(s: str) -> Optional[float]:
    """Parse a single numeric value, or return None when ambiguous.

    Ambiguity matters: ``(1, 2)`` contains two numbers and must not be graded
    as correct against gold ``2``. In that case the symbolic/string comparator
    gets the final say.
    """
    raw = (s or "").strip().strip("*$ ").strip()
    if raw.startswith("\\(") and raw.endswith("\\)"):
        raw = raw[2:-2].strip()
    base_value = _parse_base_number(raw)
    if base_value is not None:
        return base_value
    # A mixed number must be read before _latex_to_plain, which would turn
    # "137\frac{1}{2}" into the product "137((1)/(2))".
    mixed = re.fullmatch(
        r"([-+]?\d+)\s*(?:\\frac\{(\d+)\}\{(\d+)\}|\\frac\s*(\d)\s*(\d))",
        raw,
    )
    if mixed:
        whole = float(mixed.group(1))
        num = float(mixed.group(2) or mixed.group(4))
        den = float(mixed.group(3) or mixed.group(5))
        if den:
            return whole + math.copysign(num / den, whole)

    t = _latex_to_plain(s)
    if not t:
        return None
    # Models often bold the final value: "**13 年**".
    t = t.strip().strip("*").strip()
    t = re.sub(r"(?<=\d),(?=\d{3}(?:\D|$))", "", t)

    frac = _parse_fraction(t)
    if frac is not None:
        return frac

    match = _NUMERIC_VALUE_RE.fullmatch(t)
    if not match:
        return None
    unit = (match.group("unit") or "").strip().lower()
    if unit in _MATH_UNITS:
        return None
    try:
        value = float(match.group("num"))
    except ValueError:
        return None
    if match.group("pct") or unit in {"percent", "percentage"}:
        return value / 100.0
    return value


def _blocked_lines(raw_lines: list[str]) -> set[int]:
    blocked: set[int] = set()
    i = 0
    while i < len(raw_lines):
        if _VERIFICATION_HEADER_RE.match(raw_lines[i].strip()):
            j = i
            while j < len(raw_lines) and raw_lines[j].strip():
                blocked.add(j)
                j += 1
            i = j
        else:
            i += 1
    return blocked


def _numeric_candidate(text: str) -> Optional[float]:
    """Pick one number from a verbose answer when the gold is a single value.

    Models often end with a sentence such as "so the profit is **$70,000**"
    (the last number) or "最终答案：需要 160 分钟，即 2 小时 40 分钟"
    (the first number after the marker). This helper is only consulted after
    exact/numeric/set/symbolic comparison has failed, and only when the gold
    itself parses as one number, so it cannot turn a multi-answer or symbolic
    gold into a numeric guess.
    """
    raw_lines = (text or "").splitlines()
    if not any(raw_lines):
        return None

    # Mark verification blocks first. The answer is usually the bottom-most
    # numeric line *outside* such a block.
    blocked = _blocked_lines(raw_lines)

    for idx in range(len(raw_lines) - 1, -1, -1):
        if idx in blocked:
            continue
        line = raw_lines[idx].strip()
        if not line:
            continue
        if _INTERVAL_RESTATEMENT_RE.search(line):
            continue
        line = _strip_parenthetical_tail(line)
        plain = _latex_to_plain(line).replace(",", "")
        plain = _strip_restatement(plain)
        marker = _ANSWER_WORD_RE.search(plain)
        if marker:
            # The marker may open a full sentence ("答案：4 小时结束时，John
            # 离家 45 英里"), so take the last number of its first sentence,
            # not the first number overall. A trailing distractor sentence is
            # excluded.
            after = re.split(r"[。！？!?]", plain[marker.end():], maxsplit=1)[0]
            if _NUMBER_RE.search(after):
                segment = after
            else:
                # "答案正确" is a verdict, not an answer marker; the value is
                # before it on the same line.
                segment = plain[:marker.start()]
        else:
            segment = plain
        segment = _INLINE_VERIFICATION_RE.split(segment, maxsplit=1)[0]
        nums = _NUMBER_RE.findall(segment)
        if not nums:
            continue

        # Base notation ("999_10 = 4343_6") is one value, not its digits.
        bases = list(_BASE_NUMBER_RE.finditer(segment))
        if bases:
            base_value = _parse_base_number(bases[-1].group(0))
            if base_value is not None:
                return base_value

        # Mixed numbers ("137 1/2", "1 4/5") are more specific than their
        # component numbers, and the last one in the final line is the answer.
        mixed = list(_MIXED_NUMBER_RE.finditer(segment))
        if mixed:
            match = mixed[-1]
            whole = float(match.group(1))
            num = float(match.group(2) or match.group(4))
            den = float(match.group(3) or match.group(5))
            if den:
                return whole + math.copysign(num / den, whole)

        # A final fraction ("... = \frac{1997}{2}", "... 即 49/1") would
        # otherwise be read as its denominator. Accept it when it ends the
        # line, or when its value is restated by a nearby number ("49, 即
        # 49/1").
        numeric_nums = []
        for raw_num in nums:
            try:
                numeric_nums.append(float(raw_num))
            except ValueError:
                pass
        fractions = list(_FRACTION_RE.finditer(segment))
        if fractions:
            match = fractions[-1]
            num = float(match.group(1) or match.group(3))
            den = float(match.group(2) or match.group(4))
            if den:
                value = num / den
                tail = segment[match.end():].strip(" 。.，,；;")
                if len(tail) <= 2 or any(
                    math.isclose(value, other, rel_tol=1e-4, abs_tol=1e-9)
                    for other in numeric_nums
                ):
                    return value

        # "... 为 y=\frac{4}{3}。低次项..." — the fraction is introduced as
        # the answer, so later explanation numbers are irrelevant.
        answer_frac = _ANSWER_FRACTION_RE.search(segment)
        if answer_frac:
            den = float(answer_frac.group(2))
            if den:
                return float(answer_frac.group(1)) / den

        # A bolded clause usually carries the final answer ("**9 个人可**",
        # "**3 棵 ... 等于 1 只**"). Prefer its first number over the last
        # number of the sentence, which may be the unit or a restatement.
        # ``2**8`` is a converted exponent, not markdown bold; an opening
        # ``**`` directly after a digit/letter is the exponent operator.
        bold = re.search(r"(?<![\dA-Za-z)])\*\*(.+?)\*\*|__(.+?)__", segment)
        if bold:
            bold_plain = _latex_to_plain(bold.group(1) or bold.group(2) or "")
            bold_nums = _NUMBER_RE.findall(bold_plain)
            if bold_nums:
                try:
                    return float(bold_nums[0])
                except ValueError:
                    pass

        try:
            return float(nums[-1])
        except ValueError:
            continue
    return None


_SCIBENCH_APPROX_RE = re.compile(
    r"(?:约为|约等于|大约|近似为|约|approximately|approx\.?|≈)"
)


_UNIT_HINT_RE = re.compile(r"[a-zA-Z]+|天|日|小时|分钟|秒|米|厘米|毫米|千克|克|欧姆")


def _unit_hints(unit: str) -> list[str]:
    """Searchable tokens from a SciBench gold unit (``$\\mathrm{mi}/\\mathrm{h}$``).

    Only distinctive tokens are kept so a number can be tied to the unit the
    question asked for ("22.2 mi/h" rather than the angle "7.8°" that follows
    it in the same answer).
    """
    text = (unit or "").lower()
    text = text.replace("\\omega", "omega").replace("ω", "omega")
    text = re.sub(r"\\(?:mathrm|text|rm|it)\b", "", text)
    tokens = [
        token for token in _UNIT_HINT_RE.findall(text)
        if token not in {"h", "s", "m", "g", "l", "a", "the", "and", "text", "ext"}
    ]
    # "mi/h" keeps both; a lone "h" is too weak to disambiguate anything.
    if "h" in re.findall(r"[a-z]+", text) and "mi" in tokens:
        tokens.append("h")
    synonyms = {
        "day": ["天", "日"],
        "week": ["周", "星期"],
        "hour": ["小时"],
        "minute": ["分钟"],
        "second": ["秒"],
        "year": ["年"],
    }
    for token in list(tokens):
        tokens.extend(synonyms.get(token, []))
    return list(dict.fromkeys(tokens))


def _value_near_unit(text: str, value: float, hints: list[str]) -> bool:
    if not hints:
        return False
    plain = _latex_to_plain(text or "").lower()
    for match in _NUMBER_RE.finditer(plain):
        try:
            candidate = float(match.group())
        except ValueError:
            continue
        if not math.isclose(candidate, value, rel_tol=5e-3, abs_tol=1e-6):
            continue
        window = plain[match.end():match.end() + 36]
        if any(hint in window for hint in hints):
            return True
    return False


def _scibench_first_approx(text: str) -> Optional[float]:
    """First value introduced by an approximation marker in the final line.

    SciBench answers often read "约为 35.64 AU，约 33.15 亿英里": the first
    value is the answer and the later values are unit conversions. Scanning
    lines bottom-up (skipping note blocks) avoids picking a conversion as the
    final answer.
    """
    raw_lines = (text or "").splitlines()
    if not any(raw_lines):
        return None
    blocked = _blocked_lines(raw_lines)
    for idx in range(len(raw_lines) - 1, -1, -1):
        if idx in blocked:
            continue
        line = raw_lines[idx].strip()
        if not line:
            continue
        plain = _latex_to_plain(line)
        match = _SCIBENCH_APPROX_RE.search(plain)
        if not match:
            continue
        values = _numbers_with_scientific(plain[match.end():])
        if values:
            return values[0]
    return None


_SCI_NOTATION_RE = re.compile(
    r"(\d+(?:\.\d+)?)\s*(?:\*|×)\s*10\s*(?:\*\*|\^)\s*\(?\s*([-+]?\d+)\s*\)?"
)


def _numbers_with_scientific(segment: str) -> list[float]:
    """Numbers in a segment, including ``1.84*10**3`` and ``3.31e9``.

    A scientific-notation token is one value, not its mantissa and exponent;
    counting those separately would let ``1.19e-4`` match a gold of ``1.19``.
    A trailing ``%`` means the number is a fraction (``62.5%`` → ``0.625``),
    matching how a percent-unit gold is pre-scaled when the subset is built.
    """
    def _scale(end: int) -> float:
        return 0.01 if segment[end:].lstrip().startswith("%") else 1.0

    values: list[float] = []
    occupied: list[tuple[int, int]] = []
    for match in _SCI_NOTATION_RE.finditer(segment):
        value = float(match.group(1)) * (10 ** int(match.group(2)))
        values.append(value * _scale(match.end()))
        occupied.append((match.start(), match.end()))
    for match in re.finditer(r"(\d+(?:\.\d+)?)[eE]([-+]?\d+)", segment):
        value = float(match.group(1)) * (10 ** int(match.group(2)))
        values.append(value * _scale(match.end()))
        occupied.append((match.start(), match.end()))
    for match in _NUMBER_RE.finditer(segment):
        if any(start <= match.start() < end for start, end in occupied):
            continue
        try:
            values.append(float(match.group(0)) * _scale(match.end()))
        except ValueError:
            continue
    return values


def _approx_numeric_candidates(pred: str) -> list[float]:
    """Candidates from a SciBench-style final expression.

    Textbooks write both the exact expression and its rounded value, e.g.
    ``35.64 AU ≈ 3.31*10^9 miles``, ``sqrt(493) ≈ 22.2 mi/h``, or
    ``W ≈ 1.84*10^3 ft·lb``. The value before *or* after ``≈`` can be the
    answer, so only those positions are considered; arbitrary intermediate
    numbers elsewhere in a long solution are ignored.
    """
    plain = _latex_to_plain(pred).replace(",", "")
    candidates: list[float] = []
    # Only a value that starts the final expression is a candidate; a number
    # inside preceding prose ("we added 5 and 5") is not. Keep a leading
    # scientific-notation token intact: 1.19*10**(-4) is 1.19e-4, not 1.19.
    if re.match(r"^\s*\$?\(?[-+]?\d", plain):
        lead = re.match(
            r"^\s*\$?\(?\s*([-+]?(?:\d+(?:\.\d*)?|\.\d+))"
            r"(?:\s*(?:\*|×)\s*10\s*(?:\*\*|\^)\s*\(?\s*([-+]?\d+)\s*\)?)?",
            plain,
        )
        if lead:
            try:
                value = float(lead.group(1))
                if lead.group(2) is not None:
                    value *= 10 ** int(lead.group(2))
                candidates.append(value)
            except ValueError:
                pass
    # A final answer may be given only in exact radical form (sqrt(493)).
    if re.match(r"^\s*\(?\s*sqrt\(", plain):
        for match in re.finditer(r"sqrt\((\d+(?:\.\d+)?)\)", plain):
            candidates.append(math.sqrt(float(match.group(1))))
    for match in re.finditer(r"[≈=]", plain):
        candidates.extend(_numbers_with_scientific(plain[match.end():]))
    return candidates


_APPROX_SPLIT_RE = re.compile(
    r"\\approx|≈|约等于|约为|大约|近似为|="
)
_UNIT_CUT_RE = re.compile(r"(?:\\mathrm|\\text|\\mbox|\\Omega|\\circ|[一-鿿])")


def _finite_sum_plain(text: str) -> Optional[str]:
    r"""Translate ``\sum_{k=a}^{b} <body>`` into a sympy ``Sum`` string.

    SciBench sometimes asks for the sum itself while its gold stores the
    evaluated decimal. The limit's ``k=`` would otherwise be treated as an
    equation and cut off by ``_APPROX_SPLIT_RE``.
    """
    text = (
        (text or "")
        .replace("\\left", "")
        .replace("\\right", "")
        .replace("\\displaystyle", "")
    )
    text = re.sub(
        r"\\binom\s*\{([^{}]*)\}\s*\{([^{}]*)\}", r"binomial(\1,\2)", text,
    )
    # Use the last sum: an earlier one may be an intermediate step, and the
    # body of the final expression runs to the end of the answer.
    start = text.rfind("\\sum_")
    if start == -1:
        return None
    match = re.match(
        r"\\sum_\{([A-Za-z])=([-+]?\d+)\}\^\{([-+]?\d+)\}(.*)",
        text[start:],
        re.S,
    )
    if not match:
        return None
    index, lower, upper, body = match.groups()
    body = _UNIT_CUT_RE.split(body, maxsplit=1)[0].rstrip(" \\")
    body_plain = _latex_to_plain(body).replace(" ", "")
    body_plain = re.sub(r"[.\s\\\[\]]+$", "", body_plain)
    if not body_plain:
        return None
    return f"Sum(({body_plain}), ({index}, {lower}, {upper}))"


def _expression_value(pred: str) -> Optional[float]:
    r"""Evaluate an exact final expression such as ``1800\pi`` or ``sqrt(493)``.

    SciBench golds are decimal numbers, while models often answer in exact form
    (``1800\pi`` ft³, ``\frac{1}{17}`` Ω). Symbolic comparison cannot bridge
    that gap, and taking the first plain number would compare the mantissa of
    ``1.19e-4`` with ``1.19``. This evaluates the expression instead.
    """
    text = (pred or "").strip()
    if not text:
        return None
    plain = _finite_sum_plain(text)
    if plain is None:
        # Prefer the right-hand side of a written approximation or equation.
        text = _APPROX_SPLIT_RE.split(text)[-1].strip()
        # Drop the unit, which starts at the first \mathrm/\Omega/CJK character.
        # The cut can leave a trailing "\ " with its space stripped; remove both.
        text = _UNIT_CUT_RE.split(text, maxsplit=1)[0].rstrip(" \\")
        if not text:
            return None
        plain = _latex_to_plain(text).replace(" ", "")
    if not re.search(r"\d", plain):
        return None
    try:
        from sympy import E, Float, Integer, Rational, Symbol, binomial, pi, sqrt
        from sympy import Sum
        from sympy.parsing.sympy_parser import (
            implicit_multiplication_application,
            parse_expr,
            standard_transformations,
        )
    except Exception:
        return None
    try:
        expr = parse_expr(
            plain,
            local_dict={},
            global_dict={
                "__builtins__": {},
                "Integer": Integer,
                "Float": Float,
                "Rational": Rational,
                "Symbol": Symbol,
                "pi": pi,
                "E": E,
                "sqrt": sqrt,
                "binomial": binomial,
                "Sum": Sum,
            },
            transformations=standard_transformations
            + (implicit_multiplication_application,),
            evaluate=True,
        )
        # A lower-case ``e`` in a final expression is Euler's number
        # (``3e^{1/2}``), not a free variable. Only rewrite it when it is the
        # sole symbol; a formula with x/y or a physics ``e`` term is rejected.
        free = getattr(expr, "free_symbols", None)
        if free:
            e_symbol = Symbol("e")
            if free == {e_symbol}:
                expr = expr.subs(e_symbol, E)
            else:
                return None
        value = float(expr.evalf())
    except Exception:
        return None
    return value if math.isfinite(value) else None


def _numeric_set(s: str) -> Optional[list[float]]:
    """Parse an answer list such as ``2, 3`` / ``x=2, x=3``.

    Order is ignored. Returns None unless every part is numeric and there are
    at least two parts, so a coordinate pair does not accidentally qualify.
    """
    parts = [p.strip() for p in re.split(r"[,;，；、]|\s+and\s+", s) if p.strip()]
    if len(parts) < 2:
        return None
    values = [parse_numeric(part) for part in parts]
    if any(v is None for v in values):
        return None
    return sorted(v for v in values if v is not None)


def _looks_like_short_numeric_set(s: str) -> bool:
    """Guard the numeric fallback: ``2, 4`` is a set, prose is not.

    ``_numeric_set`` accepts unit-bearing parts, so a Chinese sentence with
    commas can accidentally look like a set. The fallback only needs to avoid
    forgiving an actual short answer list; require every part to be numeric
    and free of CJK prose.
    """
    s = (s or "").strip()
    if not s or "\n" in s or len(s) > 60:
        return False
    parts = [p.strip() for p in re.split(r"[,;，；、]|\s+and\s+", s) if p.strip()]
    if len(parts) < 2:
        return False
    return all(
        parse_numeric(part) is not None and not re.search(r"[一-鿿]", part)
        for part in parts
    )


def _same_numeric_set(a: str, b: str) -> bool:
    left = _numeric_set(a)
    right = _numeric_set(b)
    if left is None or right is None or len(left) != len(right):
        return False
    return all(
        math.isclose(x, y, rel_tol=1e-4, abs_tol=1e-6)
        for x, y in zip(left, right)
    )


_TEXT_ANSWER_RE = re.compile(r"^[a-z]{3,39}$")
_TEXT_STOPWORDS = {
    "the", "and", "for", "with", "that", "this", "from", "not", "are",
    "was", "were", "has", "have", "had", "can", "could", "would", "should",
    "yes", "no",
}


def _text_answer_mentioned(prediction: str, expected: str) -> bool:
    """A word answer such as ``\\text{Evelyn}`` appearing in the prose.

    Only applies when the gold is a short alphabetic phrase, so it cannot
    turn a numeric or symbolic answer into a substring guess.
    """
    gold = _normalize_string(expected)
    if not _TEXT_ANSWER_RE.fullmatch(gold) or gold in _TEXT_STOPWORDS:
        return False
    plain = _latex_to_plain(prediction).casefold()
    pattern = r"(?<![a-z])" + re.escape(gold) + r"(?![a-z])"
    return re.search(pattern, plain) is not None


def _equation_rhs(s: str) -> Optional[str]:
    """The right-hand side of the last ``=``, or None when there is none."""
    if "=" not in (s or ""):
        return None
    rhs = s.rsplit("=", 1)[1].strip().strip("。；;，,")
    return rhs or None


def _sympy_equiv(a: str, b: str) -> bool:
    try:
        from sympy import E, Float, Integer, Rational, Symbol, pi, simplify, sqrt
        from sympy.parsing.sympy_parser import (
            implicit_multiplication_application,
            parse_expr,
            standard_transformations,
        )
    except Exception:
        return False

    def _expr(value: str):
        value = _latex_to_plain(value)
        # A unit attached to a symbolic value ("\sqrt{5} 米") must not make
        # sympy fail; strip CJK prose and adjacent punctuation, not digits or
        # operators. Keep punctuation between numbers ("1，2") so two values
        # cannot be concatenated into "12" and falsely match a scalar gold.
        value = re.sub(
            r"[，。；：！？、（）【】“”‘’《》]*[一-鿿]+"
            r"[，。；：！？、（）【】“”‘’《》]?",
            "",
            value,
        )
        if not value:
            return None
        if "=" in value:
            left, right = value.split("=", 1)
            value = f"({left})-({right})"
        local = {name: Symbol(name) for name in "xyzabcnkmt"}
        global_dict = {
            "__builtins__": {},
            "Symbol": Symbol,
            "Integer": Integer,
            "Float": Float,
            "Rational": Rational,
            "pi": pi,
            "E": E,
            "sqrt": sqrt,
        }
        transformations = standard_transformations + (
            implicit_multiplication_application,
        )
        return parse_expr(value, local_dict=local, global_dict=global_dict,
                          transformations=transformations, evaluate=True)

    try:
        ea = _expr(a)
        eb = _expr(b)
        if ea is None or eb is None:
            return False
        diff = simplify(ea - eb)
        if diff == 0:
            return True
        equals = getattr(ea, "equals", None)
        return bool(equals and equals(eb))
    except Exception:
        return False


_MATRIX_RE = re.compile(
    r"\\begin\{(pmatrix|bmatrix|matrix|vmatrix)\}(.*?)\\end\{\1\}", re.S
)


def _matrix_entries(s: str) -> Optional[list[list[str]]]:
    """Rows of a LaTeX matrix, or None when ``s`` is not a matrix."""
    match = _MATRIX_RE.search(s or "")
    if not match:
        return None
    body = match.group(2)
    # "\\[2pt]" adds row spacing; keep the row break, drop the spacing.
    body = re.sub(r"\\\\\s*\[[^\]]*\]", r"\\\\", body)
    rows = re.split(r"\\\\", body)
    entries = [
        [entry.strip() for entry in re.split(r"&", row) if entry.strip()]
        for row in rows
    ]
    entries = [row for row in entries if row]
    return entries or None


def _matrix_equiv(a: str, b: str) -> bool:
    """Entry-wise matrix comparison, so ``\frac15`` equals ``1/5``."""
    left = _matrix_entries(a)
    right = _matrix_entries(b)
    if not left or not right or len(left) != len(right):
        return False
    for row_a, row_b in zip(left, right):
        if len(row_a) != len(row_b):
            return False
        for x, y in zip(row_a, row_b):
            if _normalize_string(x) == _normalize_string(y):
                continue
            vx = parse_numeric(x)
            vy = parse_numeric(y)
            if (
                vx is not None
                and vy is not None
                and math.isclose(vx, vy, rel_tol=1e-6, abs_tol=1e-9)
            ):
                continue
            if _sympy_equiv(x, y):
                continue
            return False
    return True


def _expand_pm(value: str) -> list[str]:
    if "\\pm" not in value and "±" not in value:
        return [value]
    return [
        value.replace("\\pm", "+").replace("±", "+"),
        value.replace("\\pm", "-").replace("±", "-"),
    ]


def _symbolic_parts(value: str) -> list[str]:
    plain = _latex_to_plain(value)
    return [part.strip() for part in re.split(r"[,;，；]", plain) if part.strip()]


def _same_pm_set(prediction: str, expected: str) -> bool:
    r"""Compare ``3 \pm 2\sqrt{2}`` with the two values it denotes.

    The gold shorthand denotes a set; the model may spell out the same two
    values. Extra values (four instead of two) stay wrong.
    """
    if not any(token in expected or token in prediction for token in ("\\pm", "±")):
        return False
    left: list[str] = []
    for part in _symbolic_parts(prediction):
        left.extend(_expand_pm(part))
    right: list[str] = []
    for part in _symbolic_parts(expected):
        right.extend(_expand_pm(part))
    if len(left) != len(right) or len(left) < 2:
        return False
    remaining = list(right)
    for part in left:
        for index, other in enumerate(remaining):
            if _sympy_equiv(part, other):
                remaining.pop(index)
                break
        else:
            return False
    return True


# ── Grading ─────────────────────────────────────────────────────────


@dataclass(frozen=True)
class GradeResult:
    correct: bool
    method: str          # exact | numeric | numeric_set | matrix | symbolic
                         # | equation_rhs | text | numeric_final
                         # | numeric_approx | string | none
    predicted: str
    gold: str


def grade_answer(
    prediction: str,
    gold: str,
    dataset: str = "",
    unit: str = "",
) -> GradeResult:
    """Compare a model answer with the gold answer.

    ``prediction`` may be raw model prose; it is extracted first. ``gold`` may
    also carry a marker (GSM8K's ``####`` or a ``\\boxed{}``), so extraction is
    applied to both sides.
    """
    pred = extract_prediction(prediction, dataset)
    expected = extract_prediction(str(gold), dataset)
    if not pred:
        return GradeResult(False, "none", pred, expected)

    pred_norm = _normalize_string(pred)
    gold_norm = _normalize_string(expected)
    if pred_norm == gold_norm:
        return GradeResult(True, "exact", pred, expected)

    pv = parse_numeric(pred)
    gv = parse_numeric(expected)
    if pv is not None and gv is not None:
        if math.isclose(pv, gv, rel_tol=1e-4, abs_tol=1e-6):
            return GradeResult(True, "numeric", pred, expected)

    # A boxed MATH answer may pair an exact form with a decimal or percentage
    # ("\frac{2240}{78125}\approx 2.8672\%"). Either side is the same answer.
    if (
        gv is not None
        and "scibench" not in (dataset or "").lower()
        and ("\\approx" in pred or "≈" in pred)
    ):
        for part in re.split(r"\\approx|≈", pred):
            part = part.strip()
            if not part or part == pred:
                continue
            candidate = parse_numeric(part)
            if candidate is not None and math.isclose(
                candidate, gv, rel_tol=1e-4, abs_tol=1e-6,
            ):
                return GradeResult(True, "numeric", part, expected)
            if _sympy_equiv(part, expected):
                return GradeResult(True, "symbolic", part, expected)

    if _same_numeric_set(pred, expected):
        return GradeResult(True, "numeric_set", pred, expected)

    if _same_pm_set(pred, expected):
        return GradeResult(True, "symbolic", pred, expected)

    if _matrix_equiv(pred, expected):
        return GradeResult(True, "matrix", pred, expected)

    if _sympy_equiv(pred, expected):
        return GradeResult(True, "symbolic", pred, expected)

    # A prose final line may contain the answer as inline math
    # ("... 得到 \(y=-2x\)，写成斜截式为 \(y=-2x+0\)"). Try the math segments
    # of the last line when the gold is an equation.
    if "=" in expected or "＝" in expected:
        for segment in _inline_math_segments(_last_nonempty_line(prediction)):
            if _normalize_string(segment) == gold_norm or _sympy_equiv(segment, expected):
                return GradeResult(True, "symbolic", segment, expected)

    # Models often box an equation rather than the isolated answer:
    # "\boxed{\sum ... = p-q}". Compare the RHS with the gold.
    rhs = _equation_rhs(pred)
    if rhs:
        if _normalize_string(rhs) == gold_norm:
            return GradeResult(True, "equation_rhs", rhs, expected)
        if gv is not None:
            rv = parse_numeric(rhs)
            if rv is not None and math.isclose(rv, gv, rel_tol=1e-4, abs_tol=1e-6):
                return GradeResult(True, "equation_rhs", rhs, expected)
        if _sympy_equiv(rhs, expected):
            return GradeResult(True, "equation_rhs", rhs, expected)

    # Word answers ("Evelyn") are stated inside the prose, not as a formula.
    if _text_answer_mentioned(prediction, expected):
        return GradeResult(True, "text", pred, expected)

    # Last resort for verbose, prose-style answers when the gold is one number:
    # pick the number the model actually presented as final (after a marker, or
    # the last number in the final line). Do not do this when the prediction is
    # itself a multi-number set -- that would forgive a wrong extra answer.
    if gv is not None and not _looks_like_short_numeric_set(pred):
        candidate = _numeric_candidate(prediction)
        if candidate is not None and math.isclose(
            candidate, gv, rel_tol=1e-4, abs_tol=1e-6,
        ):
            return GradeResult(True, "numeric_final", f"{candidate:g}", expected)

    # SciBench golds are high-precision textbook values; the final expression
    # often pairs an exact form with a rounded one ("35.64 AU ≈ 3.31e9 miles",
    # "sqrt(493) ≈ 22.2 mi/h"). Compare the values adjacent to ≈/=. The 1e-3
    # tolerance covers 3-significant-figure rounding, not wrong answers.
    if gv is not None and "scibench" in (dataset or "").lower():
        # 0.5% is half a unit in the third significant figure, which is the
        # precision SciBench textbook answers are usually given to. The old
        # 0.1% rejected 6.99e7 against a gold of 7e7.
        for candidate in _approx_numeric_candidates(pred):
            if math.isclose(candidate, gv, rel_tol=5e-3, abs_tol=1e-6):
                return GradeResult(True, "numeric_approx", pred, expected)
        exact = _expression_value(pred)
        if (
            exact is not None
            and math.isclose(exact, gv, rel_tol=5e-3, abs_tol=1e-6)
        ):
            return GradeResult(True, "numeric_approx", pred, expected)
        hints = _unit_hints(unit)
        if hints and _value_near_unit(prediction, gv, hints):
            return GradeResult(True, "numeric_approx", pred, expected)
        first_approx = _scibench_first_approx(prediction)
        if (
            first_approx is not None
            and math.isclose(first_approx, gv, rel_tol=5e-3, abs_tol=1e-6)
        ):
            return GradeResult(True, "numeric_approx", pred, expected)

        # A derivation written as one prose line may end with the exact
        # expression ("W(4) = ... = 3e^{1/2} = 3√e") rather than a decimal.
        for part in re.split(r"[=＝]", prediction[-180:])[1:]:
            part = part.strip(" 。.，,；;）)")
            if not part or len(part) > 80 or "√" in part:
                continue
            value = _expression_value(part)
            if (
                value is not None
                and math.isclose(value, gv, rel_tol=5e-3, abs_tol=1e-6)
            ):
                return GradeResult(True, "numeric_approx", part, expected)

    return GradeResult(False, "string", pred, expected)


def answers_match(
    prediction: str,
    gold: str,
    dataset: str = "",
    unit: str = "",
) -> bool:
    """Convenience wrapper for callers that only need a boolean."""
    return grade_answer(prediction, gold, dataset, unit).correct
