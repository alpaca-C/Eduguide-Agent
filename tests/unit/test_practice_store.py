"""Attempt log + mistake book behaviour."""

from __future__ import annotations

import pytest

from src.quiz import grading, practice


@pytest.fixture(autouse=True)
def isolated_db(tmp_path, monkeypatch):
    monkeypatch.setattr(practice, "DB_PATH", tmp_path / "practice.db")


def _single(stem="数据库的第三范式是什么", answer=1, check="ok"):
    return {
        "id": "q01",
        "type": "single",
        "stem": stem,
        "options": ["第一范式", "第三范式", "BCNF", "第二范式"],
        "answer": [answer],
        "explanation": "解析",
        "knowledge_point": "范式",
        "source": {"chapter": "第1章", "pages": [1, 2], "chunk_ids": ["c1"]},
        "check": check,
        "check_detail": {},
    }


def _fill(stem="3NF 的别名是什么"):
    return {
        "id": "q02",
        "type": "fill",
        "stem": stem,
        "options": [],
        "answer": ["第三范式"],
        "explanation": "",
        "knowledge_point": "",
        "source": {"chapter": "第1章", "pages": [], "chunk_ids": []},
        "check": "skipped",
        "check_detail": {},
    }


def _record(question, answer, quiz_id="0123456789ab", source="教材.pdf", duration=1200):
    return practice.record_attempt(
        quiz_id=quiz_id,
        quiz_title="第一章练习",
        source=source,
        question=question,
        user_answer=answer,
        duration_ms=duration,
    )


class TestRecordAttempt:
    def test_wrong_answer_enters_mistake_book(self):
        result = _record(_single(), [0])

        assert result["status"] == "wrong"
        assert result["attempt_id"] > 0
        assert result["question_key"] == grading.question_key(_single(), "教材.pdf")
        mistake = result["mistake"]
        assert mistake["status"] == practice.MISTAKE_LEARNING
        assert mistake["wrong_count"] == 1
        assert mistake["correct_streak"] == 0
        assert mistake["question"]["stem"] == _single()["stem"]
        assert mistake["source"] == "教材.pdf"

    def test_correct_first_answer_does_not_create_mistake(self):
        result = _record(_single(), [1])

        assert result["status"] == "correct"
        assert result["mistake"] is None
        assert practice.list_mistakes()["summary"]["total"] == 0

    def test_repeated_mistake_increments_count(self):
        _record(_single(), [0])
        result = _record(_single(), [2])

        assert result["mistake"]["wrong_count"] == 2
        assert result["mistake"]["correct_streak"] == 0

    def test_two_correct_in_a_row_master_it(self):
        _record(_single(), [0])
        first = _record(_single(), [1])
        assert first["mistake"]["correct_streak"] == 1
        assert first["mistake"]["status"] == practice.MISTAKE_LEARNING

        second = _record(_single(), [1])
        assert second["mistake"]["correct_streak"] == 2
        assert second["mistake"]["status"] == practice.MISTAKE_MASTERED

    def test_pending_and_unanswered_do_not_touch_mistakes(self):
        pending = _record(_fill(), ["第二范式"])
        unanswered = _record(_fill(), [])

        assert pending["status"] == "pending"
        assert unanswered["status"] == "unanswered"
        assert practice.list_mistakes()["summary"]["total"] == 0

    def test_attempt_keeps_snapshot_after_quiz_is_gone(self):
        _record(_single(), [0], quiz_id="deadbeefcafe")

        mistakes = practice.list_mistakes("all")["mistakes"]
        assert len(mistakes) == 1
        assert mistakes[0]["quiz_id"] == "deadbeefcafe"
        assert mistakes[0]["question"]["answer"] == [1]


class TestReview:
    def test_confirm_pending_short_answer_as_wrong(self):
        question = dict(_fill(), type="short", answer=["要点一", "要点二"])
        pending = _record(question, ["我答了一半"])
        assert pending["status"] == "ungraded"

        reviewed = practice.review_attempt(pending["attempt_id"], "wrong")
        assert reviewed["status"] == "wrong"
        assert reviewed["mistake"]["wrong_count"] == 1

    def test_confirm_pending_fill_as_correct(self):
        pending = _record(_fill(), ["第三范示"])
        assert pending["status"] == "pending"

        reviewed = practice.review_attempt(pending["attempt_id"], "correct")
        assert reviewed["status"] == "correct"
        # No prior mistake existed, so a correct confirmation creates none.
        assert reviewed["mistake"] is None

    def test_review_is_idempotent(self):
        pending = _record(_single(), [0])
        assert pending["status"] == "wrong"

        once = practice.review_attempt(pending["attempt_id"], "wrong")
        assert once["mistake"]["wrong_count"] == 1
        again = practice.review_attempt(pending["attempt_id"], "wrong")
        assert again["mistake"]["wrong_count"] == 1

    def test_mark_mistake_mastered_from_book(self):
        result = _record(_single(), [0])
        key = result["question_key"]

        updated = practice.review_mistake(key, "correct")
        assert updated["status"] == practice.MISTAKE_MASTERED
        assert updated["correct_streak"] == practice.MASTER_STREAK

        assert practice.review_mistake(key, "wrong")["wrong_count"] == 2


class TestRedo:
    def test_redo_uses_snapshot_and_can_master(self):
        result = _record(_single(), [0])
        key = result["question_key"]

        first = practice.redo_mistake(key, [1])
        assert first["status"] == "correct"
        assert first["mistake"]["correct_streak"] == 1
        assert first["mistake"]["status"] == practice.MISTAKE_LEARNING

        second = practice.redo_mistake(key, [1])
        assert second["mistake"]["status"] == practice.MISTAKE_MASTERED

    def test_redo_wrong_answer_keeps_learning(self):
        result = _record(_single(), [0])
        again = practice.redo_mistake(result["question_key"], [2])

        assert again["status"] == "wrong"
        assert again["mistake"]["wrong_count"] == 2

    def test_redo_unknown_key(self):
        assert practice.redo_mistake("0123456789abcdef", [0]) is None


class TestListAndDelete:
    def test_filters_status_and_source_with_summary(self):
        a = _record(_single(stem="A 题"), [0], source="a.pdf")
        b = _record(_single(stem="B 题"), [0], source="b.pdf")
        practice.review_mistake(b["question_key"], "correct")

        learning = practice.list_mistakes("learning")
        assert [m["question_key"] for m in learning["mistakes"]] == [a["question_key"]]
        assert learning["summary"] == {
            practice.MISTAKE_LEARNING: 1,
            practice.MISTAKE_MASTERED: 1,
            "total": 2,
        }

        only_a = practice.list_mistakes("all", source="a.pdf")
        assert len(only_a["mistakes"]) == 1
        assert only_a["summary"]["total"] == 1

    def test_delete_mistake_keeps_attempts(self):
        result = _record(_single(), [0])
        key = result["question_key"]

        assert practice.delete_mistake(key) is True
        assert practice.list_mistakes("all")["mistakes"] == []
        assert practice.get_attempt(result["attempt_id"])["status"] == "wrong"
        assert practice.delete_mistake(key) is False


def test_pre_isolation_database_is_migrated(tmp_path):
    """A practice.db from before accounts keeps its history as legacy rows."""
    import sqlite3

    conn = sqlite3.connect(practice.DB_PATH)
    conn.executescript(
        """
        CREATE TABLE attempts (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            quiz_id TEXT NOT NULL,
            quiz_title TEXT NOT NULL DEFAULT '',
            source TEXT NOT NULL DEFAULT '',
            question_key TEXT NOT NULL,
            question_id TEXT NOT NULL DEFAULT '',
            question_snapshot TEXT NOT NULL,
            user_answer TEXT NOT NULL,
            status TEXT NOT NULL,
            score REAL,
            detail TEXT NOT NULL DEFAULT '{}',
            duration_ms INTEGER NOT NULL DEFAULT 0,
            created_at TEXT NOT NULL
        );
        CREATE TABLE mistakes (
            question_key TEXT PRIMARY KEY,
            source TEXT NOT NULL DEFAULT '',
            quiz_id TEXT NOT NULL DEFAULT '',
            quiz_title TEXT NOT NULL DEFAULT '',
            question_snapshot TEXT NOT NULL,
            wrong_count INTEGER NOT NULL DEFAULT 0,
            correct_streak INTEGER NOT NULL DEFAULT 0,
            status TEXT NOT NULL DEFAULT 'learning',
            first_seen_at TEXT NOT NULL,
            last_seen_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );
        """
    )
    snapshot = '{"id": "q01", "type": "single", "stem": "旧题", "options": ["a", "b"], "answer": [0]}'
    conn.execute(
        "INSERT INTO attempts (quiz_id, quiz_title, source, question_key, "
        "question_id, question_snapshot, user_answer, status, score, "
        "created_at) VALUES ('0123456789ab', '旧练习', '旧教材.pdf', "
        "'abcdef0123456789', 'q01', ?, '[1]', 'pending', NULL, "
        "'2026-01-01T00:00:00+00:00')",
        (snapshot,),
    )
    conn.execute(
        "INSERT INTO mistakes (question_key, source, quiz_id, quiz_title, "
        "question_snapshot, wrong_count, correct_streak, status, "
        "first_seen_at, last_seen_at, updated_at) VALUES "
        "('abcdef0123456789', '旧教材.pdf', '0123456789ab', '旧练习', ?, 1, 0, "
        "'learning', '2026-01-01T00:00:00+00:00', "
        "'2026-01-01T00:00:00+00:00', '2026-01-01T00:00:00+00:00')",
        (snapshot,),
    )
    conn.commit()
    conn.close()

    legacy = practice.list_mistakes("all")
    assert legacy["summary"]["total"] == 1
    assert legacy["mistakes"][0]["question_key"] == "abcdef0123456789"
    # Real users do not see pre-isolation rows.
    assert practice.list_mistakes("all", owner_id="alice")["summary"]["total"] == 0

    # The migrated attempt id is still usable and writes stay on the row.
    reviewed = practice.review_attempt(1, "wrong")
    assert reviewed["attempt_id"] == 1
    assert reviewed["mistake"]["wrong_count"] == 2
