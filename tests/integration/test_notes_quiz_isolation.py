"""Tenant isolation for notes and quizzes.

Two authenticated users may use the same source filename (or even forge each
other's record ids) without reading, editing or deleting each other's
records.  Ownership always comes from the session cookie, never from the
request body.
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from src.auth.store import reset_auth_store
from src.notes import store as notes_store
from src.quiz import practice as practice_store
from src.quiz import store as quiz_store

PASSWORD = "correct horse battery"


@pytest.fixture
def auth_env(tmp_path, monkeypatch):
    monkeypatch.setenv("AUTH_ENABLED", "true")
    monkeypatch.setenv("AUTH_ALLOW_REGISTRATION", "false")
    monkeypatch.setenv("AUTH_DB_PATH", str(tmp_path / "auth.db"))
    monkeypatch.setenv("AUTH_BOOTSTRAP_USERNAME", "")
    monkeypatch.setenv("AUTH_BOOTSTRAP_PASSWORD", "")
    monkeypatch.setattr(notes_store, "NOTES_DIR", tmp_path / "notes")
    monkeypatch.setattr(quiz_store, "QUIZZES_DIR", tmp_path / "quizzes")
    monkeypatch.setattr(practice_store, "DB_PATH", tmp_path / "practice.db")
    reset_auth_store()
    yield tmp_path
    reset_auth_store()


def _client():
    from src.api import app

    return TestClient(app)


def _two_users():
    """Alice is the first user (admin), Bob is a plain user."""
    admin = _client()
    assert admin.post(
        "/api/auth/register",
        json={"username": "alice", "password": PASSWORD},
    ).status_code == 200
    assert admin.post(
        "/api/auth/users",
        json={"username": "bob", "password": PASSWORD, "role": "user"},
    ).status_code == 200

    bob = _client()
    assert bob.post(
        "/api/auth/login",
        json={"username": "bob", "password": PASSWORD},
    ).status_code == 200
    alice_id = admin.get("/api/auth/me").json()["user"]["id"]
    bob_id = bob.get("/api/auth/me").json()["user"]["id"]
    return admin, bob, alice_id, bob_id


def _note(owner_id: str, digest: str = "note-digest") -> dict:
    return notes_store.create(
        "book.pdf", "# 笔记", title="共享书名", digest=digest, owner_id=owner_id
    )


def _quiz(owner_id: str, digest: str = "quiz-digest") -> dict:
    return quiz_store.create(
        "book.pdf",
        [{"id": "q01", "type": "single", "stem": "题干", "options": ["a", "b"]}],
        title="共享书名",
        digest=digest,
        owner_id=owner_id,
    )


class TestNotesIsolation:
    def test_other_users_note_is_invisible_and_immutable(self, auth_env):
        alice, bob, alice_id, _bob_id = _two_users()
        note = _note(alice_id)

        assert [n["id"] for n in alice.get("/api/notes").json()["notes"]] == [
            note["id"]
        ]
        assert bob.get("/api/notes").json()["notes"] == []

        # 404 rather than 403: ids are not an enumeration oracle.
        assert bob.get(f"/api/notes/{note['id']}").status_code == 404
        assert bob.patch(
            f"/api/notes/{note['id']}", json={"title": "hijacked"}
        ).status_code == 404
        assert bob.delete(f"/api/notes/{note['id']}").status_code == 404
        assert bob.post(
            f"/api/notes/{note['id']}/refine", json={"instruction": "改写"}
        ).status_code == 404

        # Alice's record is untouched and still editable by her.
        still = alice.get(f"/api/notes/{note['id']}")
        assert still.status_code == 200
        assert still.json()["title"] == "共享书名"
        assert alice.patch(
            f"/api/notes/{note['id']}", json={"title": "我的标题"}
        ).status_code == 200
        assert alice.delete(f"/api/notes/{note['id']}").status_code == 200

    def test_same_source_filename_can_back_notes_for_both_users(self, auth_env):
        alice, bob, alice_id, bob_id = _two_users()
        _note(alice_id, "a")
        _note(bob_id, "b")

        alice_notes = alice.get("/api/notes?source=book.pdf").json()["notes"]
        bob_notes = bob.get("/api/notes?source=book.pdf").json()["notes"]
        assert len(alice_notes) == len(bob_notes) == 1
        assert alice_notes[0]["source"] == bob_notes[0]["source"] == "book.pdf"
        assert alice_notes[0]["id"] != bob_notes[0]["id"]

    def test_legacy_note_is_admin_only(self, auth_env):
        alice, bob, _alice_id, _bob_id = _two_users()
        legacy = _note("")  # written before accounts existed

        assert [n["id"] for n in alice.get("/api/notes").json()["notes"]] == [
            legacy["id"]
        ]
        assert bob.get("/api/notes").json()["notes"] == []
        assert bob.get(f"/api/notes/{legacy['id']}").status_code == 404

    def test_cannot_generate_from_another_users_document(self, auth_env, monkeypatch):
        import src.api.router_notes as router_notes

        alice, bob, alice_id, _bob_id = _two_users()

        class FakeVS:
            def has_document(self, filename, owner_id=""):
                return owner_id == alice_id and filename == "book.pdf"

            def get_doc_names(self, owner_id=""):
                return ["book.pdf"] if owner_id == alice_id else []

            def get_document_outline(self, filename, owner_id=""):
                return ["第1章"] if owner_id == alice_id else []

        monkeypatch.setattr(router_notes, "vs", FakeVS())

        assert bob.get("/api/notes/documents").json()["documents"] == []
        assert [
            d["filename"] for d in alice.get("/api/notes/documents").json()["documents"]
        ] == ["book.pdf"]

        resp = bob.post("/api/notes", json={"source": "book.pdf"})
        assert resp.status_code == 404


class TestQuizzesIsolation:
    def test_other_users_quiz_is_invisible_and_immutable(self, auth_env):
        alice, bob, alice_id, _bob_id = _two_users()
        quiz = _quiz(alice_id)

        assert [q["id"] for q in alice.get("/api/quizzes").json()["quizzes"]] == [
            quiz["id"]
        ]
        assert bob.get("/api/quizzes").json()["quizzes"] == []

        assert bob.get(f"/api/quizzes/{quiz['id']}").status_code == 404
        assert bob.patch(
            f"/api/quizzes/{quiz['id']}", json={"title": "hijacked"}
        ).status_code == 404
        assert bob.delete(f"/api/quizzes/{quiz['id']}").status_code == 404
        assert bob.post(
            f"/api/quizzes/{quiz['id']}/questions",
            json={"type": "judge", "stem": "题干", "answer": [0]},
        ).status_code == 404
        assert bob.patch(
            f"/api/quizzes/{quiz['id']}/questions/q01",
            json={"stem": "hijacked"},
        ).status_code == 404
        assert bob.delete(
            f"/api/quizzes/{quiz['id']}/questions/q01"
        ).status_code == 404

        still = alice.get(f"/api/quizzes/{quiz['id']}")
        assert still.status_code == 200
        assert len(still.json()["questions"]) == 1
        assert alice.delete(f"/api/quizzes/{quiz['id']}").status_code == 200

    def test_legacy_quiz_is_admin_only(self, auth_env):
        alice, bob, _alice_id, _bob_id = _two_users()
        legacy = _quiz("")

        assert [q["id"] for q in alice.get("/api/quizzes").json()["quizzes"]] == [
            legacy["id"]
        ]
        assert bob.get("/api/quizzes").json()["quizzes"] == []
        assert bob.get(f"/api/quizzes/{legacy['id']}").status_code == 404

    def test_cannot_generate_from_another_users_document(self, auth_env, monkeypatch):
        import src.api.router_quiz as router_quiz

        alice, bob, alice_id, _bob_id = _two_users()

        class FakeVS:
            def has_document(self, filename, owner_id=""):
                return owner_id == alice_id and filename == "book.pdf"

            def get_doc_names(self, owner_id=""):
                return ["book.pdf"] if owner_id == alice_id else []

            def get_document_outline(self, filename, owner_id=""):
                return ["第1章"] if owner_id == alice_id else []

        monkeypatch.setattr(router_quiz, "vs", FakeVS())

        assert bob.get("/api/quizzes/documents").json()["documents"] == []
        assert [
            d["filename"]
            for d in alice.get("/api/quizzes/documents").json()["documents"]
        ] == ["book.pdf"]

        resp = bob.post("/api/quizzes", json={"source": "book.pdf"})
        assert resp.status_code == 404


PRACTICE_QUESTION = {
    "id": "q01",
    "type": "single",
    "difficulty": "easy",
    "stem": "2 + 2 等于几？",
    "options": ["4", "5"],
    "answer": [0],
    "explanation": "",
    "knowledge_point": "加法",
    "source": {"chapter": "第1章", "pages": [], "chunk_ids": []},
    "check": "ok",
    "check_detail": {},
}

WRONG_ANSWER = [{"question_id": "q01", "answer": [1]}]


class TestPracticeIsolation:
    def _quiz(self, owner_id: str) -> dict:
        return quiz_store.create(
            "book.pdf",
            [dict(PRACTICE_QUESTION)],
            title="练习",
            owner_id=owner_id,
        )

    def test_attempts_and_mistakes_are_scoped_to_their_owner(self, auth_env):
        alice, bob, alice_id, bob_id = _two_users()
        alice_quiz = self._quiz(alice_id)
        bob_quiz = self._quiz(bob_id)

        # Bob cannot submit answers against Alice's quiz.
        assert bob.post(
            "/api/practice/attempts",
            json={"quiz_id": alice_quiz["id"], "answers": WRONG_ANSWER},
        ).status_code == 404

        alice_wrong = alice.post(
            "/api/practice/attempts",
            json={"quiz_id": alice_quiz["id"], "answers": WRONG_ANSWER},
        ).json()["results"][0]
        bob_wrong = bob.post(
            "/api/practice/attempts",
            json={"quiz_id": bob_quiz["id"], "answers": WRONG_ANSWER},
        ).json()["results"][0]

        # Same stem -> same question_key, but the rows stay separate.
        assert alice_wrong["question_key"] == bob_wrong["question_key"]
        alice_mistakes = alice.get("/api/practice/mistakes").json()
        bob_mistakes = bob.get("/api/practice/mistakes").json()
        assert alice_mistakes["summary"]["total"] == 1
        assert bob_mistakes["summary"]["total"] == 1
        assert alice_mistakes["mistakes"][0]["quiz_id"] == alice_quiz["id"]
        assert bob_mistakes["mistakes"][0]["quiz_id"] == bob_quiz["id"]

        # Bob cannot amend Alice's attempt.
        key = alice_wrong["question_key"]
        assert bob.post(
            f"/api/practice/attempts/{alice_wrong['attempt_id']}/review",
            json={"result": "correct"},
        ).status_code == 404

        # The key is the same for both users (same stem), so key-based
        # actions resolve to the caller's *own* row, never Alice's.
        assert bob.post(
            f"/api/practice/mistakes/{key}/review", json={"result": "correct"}
        ).status_code == 200
        assert bob.get("/api/practice/mistakes").json()["mistakes"] == []
        alice_rows = alice.get("/api/practice/mistakes").json()["mistakes"]
        assert len(alice_rows) == 1
        assert alice_rows[0]["status"] == "learning"

        assert bob.delete(f"/api/practice/mistakes/{key}").status_code == 200
        assert bob.post(
            f"/api/practice/mistakes/{key}/redo", json={"answer": [0]}
        ).status_code == 404
        assert len(alice.get("/api/practice/mistakes").json()["mistakes"]) == 1

        # Alice mastering her item does not touch Bob's (now deleted) row.
        assert alice.post(
            f"/api/practice/mistakes/{key}/review", json={"result": "correct"}
        ).status_code == 200
        assert alice.get("/api/practice/mistakes").json()["mistakes"] == []

    def test_legacy_practice_rows_are_admin_only(self, auth_env):
        alice, bob, _alice_id, _bob_id = _two_users()
        practice_store.record_attempt(
            quiz_id="0123456789ab",
            quiz_title="旧练习",
            source="book.pdf",
            question=dict(PRACTICE_QUESTION),
            user_answer=[1],
        )

        assert alice.get("/api/practice/mistakes").json()["summary"]["total"] == 1
        assert bob.get("/api/practice/mistakes").json()["summary"]["total"] == 0
