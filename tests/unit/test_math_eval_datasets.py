"""Local dataset adapters for the math evaluation harness."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.evaluation.math_eval.datasets import adapt_item, load_items

FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "math_eval_sample.jsonl"


class TestAdaptItem:
    def test_question_and_answer_aliases(self):
        item = adapt_item({
            "problem_id": "p1",
            "problem": "1+1?",
            "solution": r"\boxed{2}",
        }, dataset="math")
        assert item.id == "p1"
        assert item.question == "1+1?"
        assert item.answer == r"\boxed{2}"

    def test_missing_question_raises(self):
        with pytest.raises(ValueError, match="missing question"):
            adapt_item({"answer": "1"})

    def test_missing_answer_raises(self):
        with pytest.raises(ValueError, match="missing answer"):
            adapt_item({"question": "1+1?"})

    def test_meta_keeps_extra_fields(self):
        item = adapt_item({
            "id": "x",
            "question": "q",
            "answer": "a",
            "difficulty": "hard",
        })
        assert item.meta["difficulty"] == "hard"


class TestLoadItems:
    def test_jsonl_fixture(self):
        items = load_items(FIXTURE, dataset="sample")
        assert len(items) == 5
        assert items[0].id == "sample-1"
        assert items[0].dataset == "sample"

    def test_limit_and_offset(self):
        items = load_items(FIXTURE, limit=2, offset=1)
        assert [i.id for i in items] == ["sample-2", "sample-3"]

    def test_json_list(self, tmp_path):
        path = tmp_path / "data.json"
        path.write_text(json.dumps([
            {"id": "1", "question": "q1", "answer": "a1"},
            {"id": "2", "question": "q2", "answer": "a2"},
        ]), encoding="utf-8")
        assert len(load_items(path)) == 2

    def test_json_wrapped_list(self, tmp_path):
        path = tmp_path / "data.json"
        path.write_text(json.dumps({
            "items": [{"question": "q", "answer": "a"}],
        }), encoding="utf-8")
        items = load_items(path, dataset="gsm8k")
        assert items[0].id == "gsm8k-0"

    def test_duplicate_ids_are_disambiguated(self, tmp_path):
        path = tmp_path / "data.jsonl"
        rows = [
            {"id": "same", "question": "q1", "answer": "1"},
            {"id": "same", "question": "q2", "answer": "2"},
        ]
        path.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
        items = load_items(path)
        assert [i.id for i in items] == ["same", "same#1"]

    def test_invalid_jsonl_reports_line(self, tmp_path):
        path = tmp_path / "bad.jsonl"
        path.write_text('{"question": "q", "answer": "a"}\nnot json\n', encoding="utf-8")
        with pytest.raises(ValueError, match=":2: invalid JSON"):
            load_items(path)

    def test_missing_file_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            load_items(tmp_path / "nope.jsonl")
