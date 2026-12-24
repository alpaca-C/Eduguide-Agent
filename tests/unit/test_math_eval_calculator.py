"""Safe calculator used by the ReAct baseline."""

from __future__ import annotations

import pytest

from src.evaluation.math_eval.calculator import (
    CalculatorError,
    calculate,
    calculator_tool,
)


class TestCalculate:
    def test_basic_arithmetic(self):
        assert calculate("2 + 3 * 4") == "14"

    def test_power_and_sqrt(self):
        assert calculate("2^10") == "1024"
        assert calculate("sqrt(81)") == "9"

    def test_constants_and_functions(self):
        assert calculate("round(pi, 2)") == "3.14"

    def test_integer_valued_float_is_rendered_as_int(self):
        assert calculate("10 / 2") == "5"

    def test_division_by_zero_is_an_error(self):
        with pytest.raises(CalculatorError, match="division by zero"):
            calculate("1 / 0")


class TestSafety:
    @pytest.mark.parametrize("expr", [
        "__import__('os').system('echo hacked')",
        "open('x')",
        "x + 1",
        "2 ** 100000",
        "[1, 2][0]",
        "lambda: 1",
    ])
    def test_rejects_unsafe_input(self, expr):
        with pytest.raises(CalculatorError):
            calculate(expr)

    def test_tool_wrapper_returns_error_string(self):
        assert calculator_tool("1/0").startswith("ERROR:")
