"""Quiz records: flat storage, metadata listing, digest lookup, deletion."""

from __future__ import annotations

import pytest

from src.quiz import store


@pytest.fixture(autouse=True)
def isolated_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(store, "QUIZZES_DIR", tmp_path)
    yield tmp_path


def _questions(n=2):
    return [
        {"id": f"q{i + 1:02d}", "type": "single", "stem": f"题目 {i + 1}"}
        for i in range(n)
    ]


def _create(source="教材.docx", **kwargs):
    return store.create(source, _questions(), **kwargs)


class TestQuizStore:
    def test_create_and_get(self):
        quiz = _create(
            title="第一章练习",
            requirements="只要基础题",
            chapters=["第1章"],
            types=["single", "judge"],
            difficulty="easy",
            count=2,
            digest="d1",
            model="m",
            prompt_version="quiz-v1",
        )

        loaded = store.get(quiz["id"])
        assert loaded["source"] == "教材.docx"
        assert loaded["title"] == "第一章练习"
        assert loaded["requirements"] == "只要基础题"
        assert loaded["chapters"] == ["第1章"]
        assert loaded["types"] == ["single", "judge"]
        assert loaded["difficulty"] == "easy"
        assert loaded["count"] == 2
        assert loaded["prompt_version"] == "quiz-v1"
        assert len(loaded["questions"]) == 2
        assert loaded["created_at"] and loaded["updated_at"]

    def test_default_title(self):
        assert _create(source="NLP知识体系(1).docx")["title"] == "NLP知识体系(1) 练习题"

    def test_invalid_id_is_not_a_path(self):
        assert store.get("../../etc/passwd") is None
        assert store.delete("../../etc/passwd") is False

    def test_list_filters_by_source_and_hides_questions(self):
        _create(source="a.pdf")
        _create(source="b.pdf")

        quizzes = store.list_quizzes("a.pdf")
        assert len(quizzes) == 1
        assert quizzes[0]["source"] == "a.pdf"
        assert "questions" not in quizzes[0]
        assert quizzes[0]["question_count"] == 2

    def test_list_is_newest_first(self, monkeypatch):
        times = iter([
            "2026-10-29T10:00:00+00:00",
            "2026-10-29T11:00:00+00:00",
        ])
        monkeypatch.setattr(store, "_now", lambda: next(times))

        first = _create()
        second = _create()
        ids = [q["id"] for q in store.list_quizzes()]
        assert ids == [second["id"], first["id"]]

    def test_update_patches_only_given_fields(self):
        quiz = _create(title="旧标题", digest="d1")

        updated = store.update(quiz["id"], questions=_questions(3), title="新标题")

        assert updated["title"] == "新标题"
        assert len(updated["questions"]) == 3
        assert updated["digest"] == "d1"
        assert store.get(quiz["id"])["questions"][0]["stem"] == "题目 1"

    def test_usage_round_trips_and_can_be_updated(self):
        usage = {"calls": 3, "total_tokens": 1200, "elapsed_ms": 4100}
        quiz = _create(usage=usage)

        assert store.get(quiz["id"])["usage"] == usage
        store.update(quiz["id"], last_usage={"calls": 1, "total_tokens": 300})
        assert store.get(quiz["id"])["last_usage"]["calls"] == 1
        assert store.get(quiz["id"])["usage"]["total_tokens"] == 1200

    def test_update_missing_returns_none(self):
        assert store.update("0123456789ab", title="x") is None

    def test_delete(self):
        quiz = _create()
        assert store.delete(quiz["id"]) is True
        assert store.get(quiz["id"]) is None
        assert store.delete(quiz["id"]) is False

    def test_find_by_digest(self):
        quiz = _create(source="a.pdf", digest="abc")

        assert store.find("a.pdf", "abc")["id"] == quiz["id"]
        assert store.find("a.pdf", "other") is None
        assert store.find("b.pdf", "abc") is None

    def test_corrupt_file_is_ignored(self, isolated_dir):
        quiz = _create()
        (isolated_dir / f"{quiz['id']}.json").write_text("{not json", encoding="utf-8")

        assert store.get(quiz["id"]) is None
        assert store.list_quizzes() == []
