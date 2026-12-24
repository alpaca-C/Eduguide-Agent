"""Safe arithmetic calculator for the ReAct baseline.

The ReAct arm gets a calculator because that is the canonical ReAct setup for
math: Thought → Action(calculator) → Observation → … → Final. The production
``calculating`` path has no calculator, so the baseline is intentionally given
a small advantage; if the orchestrated path still wins, the result is not an
artifact of tool access.

Safety: the expression is parsed with ``ast`` and evaluated by a whitelist
walker. No names, attributes, subscripts, comprehensions, or calls outside the
approved math functions are allowed.
"""

from __future__ import annotations

import ast
import math
import operator
import re
from typing import Any


class CalculatorError(ValueError):
    """Raised for an invalid or unsafe calculator expression."""


_MAX_EXPRESSION_LEN = 500
_MAX_EXPONENT = 1000

_BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

_UNARY_OPS = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

_FUNCTIONS: dict[str, Any] = {
    "abs": abs,
    "sqrt": math.sqrt,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "asin": math.asin,
    "acos": math.acos,
    "atan": math.atan,
    "log": math.log,
    "log10": math.log10,
    "ln": math.log,
    "exp": math.exp,
    "floor": math.floor,
    "ceil": math.ceil,
    "round": round,
    "factorial": math.factorial,
}

_CONSTANTS = {
    "pi": math.pi,
    "e": math.e,
    "tau": math.tau,
}


def _normalize(expr: str) -> str:
    expr = (expr or "").strip()
    if not expr:
        raise CalculatorError("empty expression")
    if len(expr) > _MAX_EXPRESSION_LEN:
        raise CalculatorError("expression too long")
    # Drop thousands separators (1,234) but keep argument commas in
    # round(x, 2) / log(x, base).
    expr = re.sub(r"(?<=\d),(?=\d{3}(?:\D|$))", "", expr)
    return (
        expr.replace("^", "**")
        .replace("×", "*")
        .replace("÷", "/")
        .replace("−", "-")
    )


def _eval_node(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _eval_node(node.body)
    if isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            return node.value
        raise CalculatorError("only numeric constants are allowed")
    if isinstance(node, ast.BinOp):
        op = _BIN_OPS.get(type(node.op))
        if op is None:
            raise CalculatorError("operator not allowed")
        left = _eval_node(node.left)
        right = _eval_node(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > _MAX_EXPONENT:
            raise CalculatorError("exponent too large")
        return op(left, right)
    if isinstance(node, ast.UnaryOp):
        op = _UNARY_OPS.get(type(node.op))
        if op is None:
            raise CalculatorError("unary operator not allowed")
        return op(_eval_node(node.operand))
    if isinstance(node, ast.Name):
        if node.id in _CONSTANTS:
            return _CONSTANTS[node.id]
        raise CalculatorError(f"name not allowed: {node.id}")
    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name) or node.func.id not in _FUNCTIONS:
            raise CalculatorError("function not allowed")
        if node.keywords:
            raise CalculatorError("keyword arguments not allowed")
        args = [_eval_node(arg) for arg in node.args]
        return _FUNCTIONS[node.func.id](*args)
    raise CalculatorError(f"syntax not allowed: {type(node).__name__}")


def calculate(expression: str) -> str:
    """Evaluate a safe arithmetic expression and return a compact string.

    Raises ``CalculatorError`` on invalid input; the ReAct loop turns that into
    an Observation rather than aborting the run.
    """
    expr = _normalize(expression)
    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError as exc:
        raise CalculatorError(f"syntax error: {exc.msg}") from exc
    try:
        value = _eval_node(tree)
    except CalculatorError:
        raise
    except (ArithmeticError, ValueError, TypeError) as exc:
        raise CalculatorError(str(exc)) from exc

    if isinstance(value, float):
        if not math.isfinite(value):
            raise CalculatorError("result is not finite")
        if value.is_integer():
            return str(int(value))
        return f"{value:.12g}"
    return str(value)


def calculator_tool(expression: str) -> str:
    """Tool-shaped wrapper: return an Observation string, never raise."""
    try:
        return calculate(expression)
    except CalculatorError as exc:
        return f"ERROR: {exc}"
