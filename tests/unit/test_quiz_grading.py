"""Deterministic grading rules for S2 practice."""

from __future__ import annotations

import pytest

from src.quiz import grading


def _q(qtype: str, answer, *, options=None, check="ok", stem="题干内容", **extra):
    return {
        "id": "q01",
        "type": qtype,
        "answer": answer,
        "options": options if options is not None else [],
        "check": check,
        "stem": stem,
        **extra,
    }


class TestObjective:
    def test_single_correct_and_wrong(self):
        question = _q("single", [1], options=["A", "B", "C", "D"])

        assert grading.grade_question(question, [1])["status"] == "correct"
        wrong = grading.grade_question(question, [0])
        assert wrong["status"] == "wrong"
        assert wrong["detail"]["expected"] == [1]
        assert wrong["detail"]["missing"] == [1]
        assert wrong["detail"]["extra"] == [0]

    def test_single_unanswered(self):
        question = _q("single", [1], options=["A", "B", "C"])

        result = grading.grade_question(question, [])
        assert result["status"] == "unanswered"
        assert result["score"] == 0.0

    def test_accepts_letters_and_unambiguous_one_based_numbers(self):
        question = _q("single", [3], options=["A", "B", "C", "D"])

        assert grading.grade_question(question, ["D"])["status"] == "correct"
        # [4] cannot be a 0-based index on a 4-option question, so it is read
        # as 1-based and shifted to index 3.
        assert grading.grade_question(question, [4])["status"] == "correct"

    def test_multi_requires_exact_set(self):
        question = _q("multi", [0, 2], options=["A", "B", "C", "D"])

        assert grading.grade_question(question, [2, 0])["status"] == "correct"

        missing = grading.grade_question(question, [0])["detail"]
        assert missing["missing"] == [2]
        assert missing["extra"] == []

        extra = grading.grade_question(question, [0, 1, 2])["detail"]
        assert extra["missing"] == []
        assert extra["extra"] == [1]

    def test_judge(self):
        question = _q("judge", [1], options=["正确", "错误"])

        assert grading.grade_question(question, [1])["status"] == "correct"
        assert grading.grade_question(question, [0])["status"] == "wrong"

    def test_suspect_answer_key_is_flagged(self):
        question = _q("single", [0], options=["A", "B", "C"], check="suspect")

        result = grading.grade_question(question, [0])
        assert result["status"] == "correct"
        assert result["detail"]["suspicious"] is True


class TestFill:
    @pytest.mark.parametrize("user", ["第三范式", " 第 三 范 式 ", "3NF", "3nf", "答：3NF。"])
    def test_accepts_normalized_variants(self, user):
        question = _q("fill", ["第三范式", "3NF"])

        assert grading.grade_question(question, [user])["status"] == "correct"

    def test_miss_is_pending_not_wrong(self):
        question = _q("fill", ["第三范式"], check="skipped")

        result = grading.grade_question(question, ["第二范式"])
        assert result["status"] == "pending"
        assert result["score"] is None
        assert "确认" in result["detail"]["message"]

    def test_empty_is_unanswered(self):
        question = _q("fill", ["第三范式"])

        assert grading.grade_question(question, [])["status"] == "unanswered"
        assert grading.grade_question(question, ["   "])["status"] == "unanswered"


class TestShort:
    def test_short_is_ungraded(self):
        question = _q("short", ["要点一", "要点二"], check="skipped")

        result = grading.grade_question(question, ["我的回答"])
        assert result["status"] == "ungraded"
        assert result["score"] is None
        assert result["detail"]["expected"] == ["要点一", "要点二"]

    def test_empty_short_is_unanswered(self):
        question = _q("short", ["要点一"])

        assert grading.grade_question(question, [])["status"] == "unanswered"


class TestQuestionKey:
    def test_stable_across_whitespace_and_explanation_edits(self):
        first = _q("single", [0], options=["A", "B", "C"], stem="数据库  的 第三范式")
        second = dict(first, stem="数据库的第三范式", explanation="新解析")

        assert grading.question_key(first, "教材.pdf") == grading.question_key(second, "教材.pdf")

    def test_differs_by_source_type_and_stem(self):
        question = _q("single", [0], options=["A", "B", "C"], stem="同一个题干")

        key = grading.question_key(question, "a.pdf")
        assert key != grading.question_key(question, "b.pdf")
        assert key != grading.question_key(dict(question, type="judge"), "a.pdf")
        assert key != grading.question_key(dict(question, stem="另一个题干"), "a.pdf")
        assert len(key) == 16
        assert set(key) <= set("0123456789abcdef")
