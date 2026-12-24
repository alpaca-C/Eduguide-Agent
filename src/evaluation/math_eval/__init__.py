"""Math evaluation harness for the calculating path and ReAct baselines.

Entry point: ``scripts/eval_math.py``. Design notes: ``docs/math-eval.md``.
"""

from .answers import GradeResult, extract_prediction, grade_answer
from .arms import ArmResult, CalculatingArm, DirectArm, ReactArm, build_arm
from .datasets import MathItem, adapt_item, load_items
from .runner import format_summary, run_eval, summarize

__all__ = [
    "ArmResult",
    "CalculatingArm",
    "DirectArm",
    "GradeResult",
    "MathItem",
    "ReactArm",
    "adapt_item",
    "build_arm",
    "extract_prediction",
    "format_summary",
    "grade_answer",
    "load_items",
    "run_eval",
    "summarize",
]
