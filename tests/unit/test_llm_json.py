"""Lenient JSON decoding for LaTeX-bearing model output."""

from __future__ import annotations

from src.llm_json import extract_json_object, json_loads_lenient


class TestLatexBackslashes:
    def test_single_backslash_frac(self):
        data = json_loads_lenient('{"answer": "\\frac{1}{2}"}')
        assert data["answer"] == r"\frac{1}{2}"

    def test_double_backslash_frac_stays_correct(self):
        data = json_loads_lenient('{"answer": "\\\\frac{1}{2}"}')
        assert data["answer"] == r"\frac{1}{2}"

    def test_invalid_escape_sqrt(self):
        data = json_loads_lenient('{"answer": "\\sqrt{2}"}')
        assert data["answer"] == r"\sqrt{2}"

    def test_control_character_commands(self):
        for raw, expected in [
            ('{"a": "\\theta"}', r"\theta"),
            ('{"a": "\\nabla"}', r"\nabla"),
            ('{"a": "\\right)"}', r"\right)"),
            ('{"a": "\\boxed{3}"}', r"\boxed{3}"),
            ('{"a": "\\times 2"}', r"\times 2"),
        ]:
            assert json_loads_lenient(raw)["a"] == expected

    def test_escaped_backslash_before_bracket_is_preserved(self):
        raw = r'{"a": "\(150\%\) and \\[x\\]"}'
        data = json_loads_lenient(raw)
        assert data["a"] == r"\(150\%\) and \[x\]"

    def test_real_newline_is_preserved(self):
        data = json_loads_lenient('{"a": "line1\\nline2"}')
        assert data["a"] == "line1\nline2"

    def test_literal_newline_inside_json_string(self):
        data = json_loads_lenient('{"a": "line1\nline2"}')
        assert data["a"] == "line1\nline2"

    def test_nested_values_are_repaired(self):
        data = json_loads_lenient(
            '{"items": [{"answer": "\\frac{3}{4}"}], "note": "\\pi"}'
        )
        assert data["items"][0]["answer"] == r"\frac{3}{4}"
        assert data["note"] == r"\pi"


class TestExtractObject:
    def test_leading_brace_in_prose(self):
        text = '这里用 {x} 表示集合。\n{"verdict": "SUFFICIENT", "final_answer": "8"}'
        data = extract_json_object(text)
        assert data == {"verdict": "SUFFICIENT", "final_answer": "8"}

    def test_trailing_brace_in_prose(self):
        text = '{"verdict": "SUFFICIENT", "final_answer": "8"}\n注意 {不是 JSON}'
        data = extract_json_object(text)
        assert data["final_answer"] == "8"

    def test_latex_in_string(self):
        text = r'{"verdict": "SUFFICIENT", "final_answer": "\frac{14}{3}"}'
        data = extract_json_object(text)
        assert data["final_answer"] == r"\frac{14}{3}"

    def test_no_object(self):
        assert extract_json_object("没有 JSON") is None
