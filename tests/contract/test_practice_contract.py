"""HTTP contract for S2 practice/grading endpoints."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from src.api import app
from src.quiz import practice as practice_store
from src.quiz import store as quiz_store


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(quiz_store, "QUIZZES_DIR", tmp_path / "quizzes")
    monkeypatch.setattr(practice_store, "DB_PATH", tmp_path / "practice.db")
    yield TestClient(app)


def _quiz_questions():
    return [
        {
            "id": "q01", "type": "single", "difficulty": "easy",
            "stem": "数据库第三范式消除了什么依赖？",
            "options": ["部分函数依赖", "传递函数依赖", "多值依赖", "连接依赖"],
            "answer": [1], "explanation": "第三范式消除非主属性对码的传递函数依赖。",
            "knowledge_point": "范式", "source": {"chapter": "第1章", "pages": [1], "chunk_ids": ["c1"]},
            "check": "ok", "check_detail": {},
        },
        {
            "id": "q02", "type": "fill", "difficulty": "easy",
            "stem": "3NF 的英文缩写展开是什么？",
            "options": [], "answer": ["第三范式", "Third Normal Form"],
            "explanation": "", "knowledge_point": "范式",
            "source": {"chapter": "第1章", "pages": [], "chunk_ids": []},
            "check": "skipped", "check_detail": {},
        },
    ]


def _create_quiz():
    return quiz_store.create(
        "教材.pdf", _quiz_questions(), title="第一章练习", types=["single", "fill"],
    )


def test_submit_grades_objective_and_pending_fill(client):
    quiz = _create_quiz()

    response = client.post("/api/practice/attempts", json={
        "quiz_id": quiz["id"],
        "answers": [
            {"question_id": "q01", "answer": [1], "duration_ms": 1200},
            {"question_id": "q02", "answer": ["第三范示"], "duration_ms": 800},
        ],
    })

    assert response.status_code == 200
    data = response.json()
    assert data["summary"] == {"correct": 1, "pending": 1}
    by_id = {item["question_id"]: item for item in data["results"]}
    assert by_id["q01"]["status"] == "correct"
    assert by_id["q01"]["attempt_id"] > 0
    assert by_id["q01"]["question_key"]
    assert by_id["q02"]["status"] == "pending"


def test_wrong_answer_enters_and_leaves_mistake_book(client):
    quiz = _create_quiz()
    submitted = client.post("/api/practice/attempts", json={
        "quiz_id": quiz["id"],
        "answers": [{"question_id": "q01", "answer": [0]}],
    }).json()
    wrong = submitted["results"][0]
    assert wrong["status"] == "wrong"

    listing = client.get("/api/practice/mistakes").json()
    assert listing["summary"] == {"learning": 1, "mastered": 0, "total": 1}
    assert listing["mistakes"][0]["question_key"] == wrong["question_key"]

    # Correcting the recorded attempt advances the streak; a second correct
    # answer (redo) masters the item.
    reviewed = client.post(
        f"/api/practice/attempts/{wrong['attempt_id']}/review",
        json={"result": "correct"},
    ).json()
    assert reviewed["mistake"]["correct_streak"] == 1

    redo = client.post(
        f"/api/practice/mistakes/{wrong['question_key']}/redo",
        json={"answer": [1], "duration_ms": 500},
    ).json()
    assert redo["status"] == "correct"
    assert redo["mistake"]["status"] == "mastered"

    mastered = client.get("/api/practice/mistakes?status=mastered").json()
    assert len(mastered["mistakes"]) == 1
    assert client.get("/api/practice/mistakes").json()["mistakes"] == []


def test_review_unknown_attempt_and_delete(client):
    assert client.post(
        "/api/practice/attempts/999/review", json={"result": "correct"},
    ).status_code == 404
    assert client.get("/api/practice/mistakes?status=bogus").status_code == 422
    assert client.post(
        "/api/practice/mistakes/not-a-key/review", json={"result": "correct"},
    ).status_code == 404


def test_unknown_quiz_and_question_are_reported(client):
    quiz = _create_quiz()
    data = client.post("/api/practice/attempts", json={
        "quiz_id": quiz["id"],
        "answers": [{"question_id": "q99", "answer": [0]}],
    }).json()
    assert data["results"][0]["error"] == "题目不存在"

    assert client.post("/api/practice/attempts", json={
        "quiz_id": "0123456789ab", "answers": [],
    }).status_code == 404
