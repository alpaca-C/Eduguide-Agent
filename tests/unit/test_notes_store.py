"""Standalone notes: storage, lookup, and the legacy per-document migration."""

from __future__ import annotations

import json

import pytest

from src.notes import store


@pytest.fixture(autouse=True)
def isolated_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(store, "NOTES_DIR", tmp_path)
    yield tmp_path


def _create(source="教材 第二章.docx", text="# 笔记\n内容", **kwargs):
    return store.create(source, text, **kwargs)


class TestNotesStore:
    def test_create_and_get(self):
        note = _create(
            requirements="只看考点",
            digest="d1",
            model="m",
            chapters=3,
            chapter_titles=["第1章", "第2章", "第3章"],
            target_chars=2500,
        )

        loaded = store.get(note["id"])
        assert loaded["source"] == "教材 第二章.docx"
        assert loaded["requirements"] == "只看考点"
        assert loaded["notes"] == "# 笔记\n内容"
        assert loaded["chapters"] == 3
        assert loaded["chapter_titles"] == ["第1章", "第2章", "第3章"]
        assert loaded["target_chars"] == 2500
        assert loaded["created_at"] and loaded["updated_at"]

    def test_missing_returns_none(self):
        assert store.get("0123456789ab") is None

    def test_invalid_id_is_not_a_path(self):
        assert store.get("../../etc/passwd") is None
        assert store.delete("../../etc/passwd") is False

    def test_many_notes_share_one_source(self, isolated_dir):
        a = _create(requirements="简短")
        b = _create(requirements="详细")

        assert a["id"] != b["id"]
        assert len(list(isolated_dir.glob("*.json"))) == 2
        assert {n["id"] for n in store.list_notes("教材 第二章.docx")} == {a["id"], b["id"]}

    def test_list_filters_by_source_and_hides_bodies(self):
        _create(source="a.pdf")
        _create(source="b.pdf")

        notes = store.list_notes("a.pdf")
        assert len(notes) == 1
        assert notes[0]["source"] == "a.pdf"
        assert "notes" not in notes[0]
        assert notes[0]["chars"] == len("# 笔记\n内容")

    def test_list_is_newest_first(self, monkeypatch):
        times = iter([
            "2026-10-29T10:00:00+00:00",
            "2026-10-29T11:00:00+00:00",
            "2026-10-29T12:00:00+00:00",
        ])
        monkeypatch.setattr(store, "_now", lambda: next(times))

        first = _create()
        second = _create()
        store.update(first["id"], title="后来改的")

        ids = [n["id"] for n in store.list_notes()]
        assert ids[0] == first["id"]
        assert second["id"] in ids

    def test_update_patches_only_given_fields(self):
        note = _create(title="旧标题", requirements="旧要求", digest="d1")

        updated = store.update(note["id"], notes="# 新正文", title="新标题")

        assert updated["notes"] == "# 新正文"
        assert updated["title"] == "新标题"
        assert updated["requirements"] == "旧要求"
        assert updated["digest"] == "d1"

    def test_usage_round_trips_and_can_be_updated(self):
        usage = {"calls": 3, "total_tokens": 900, "elapsed_ms": 2100}
        note = _create(usage=usage)

        assert store.get(note["id"])["usage"] == usage
        store.update(note["id"], last_usage={"calls": 1, "total_tokens": 200})
        assert store.get(note["id"])["last_usage"]["total_tokens"] == 200
        assert store.get(note["id"])["usage"]["total_tokens"] == 900

    def test_update_missing_returns_none(self):
        assert store.update("0123456789ab", notes="x") is None

    def test_delete(self):
        note = _create()
        assert store.delete(note["id"]) is True
        assert store.get(note["id"]) is None
        assert store.delete(note["id"]) is False

    def test_find_by_digest(self):
        note = _create(source="a.pdf", digest="abc")

        assert store.find("a.pdf", "abc")["id"] == note["id"]
        assert store.find("a.pdf", "other") is None
        assert store.find("b.pdf", "abc") is None

    def test_corrupt_file_is_ignored(self, isolated_dir):
        note = _create()
        (isolated_dir / f"{note['id']}.json").write_text("{not json", encoding="utf-8")

        assert store.get(note["id"]) is None
        assert store.list_notes() == []


class TestLegacyMigration:
    def _write_legacy(self, filename: str, text: str):
        path = store.legacy_path(filename)
        path.write_text(
            json.dumps(
                {
                    "filename": filename,
                    "notes": text,
                    "digest": "old-digest",
                    "model": "old-model",
                    "chapters": 7,
                    "updated_at": "2026-10-29T11:03:47+00:00",
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        return path

    def test_legacy_note_becomes_a_note_once(self, isolated_dir):
        path = self._write_legacy("NLP知识体系(1).docx", "# 旧笔记")

        notes = store.list_notes("NLP知识体系(1).docx")

        assert len(notes) == 1
        assert notes[0]["digest"] == "old-digest"
        assert notes[0]["chapters"] == 7
        assert notes[0]["updated_at"] == "2026-10-29T11:03:47+00:00"
        assert not path.exists()
        assert (isolated_dir / f"{path.name}.legacy").is_file()

        # Second call must not duplicate anything.
        assert len(store.list_notes("NLP知识体系(1).docx")) == 1

    def test_legacy_body_is_kept(self):
        self._write_legacy("a.pdf", "# 旧笔记")

        note = store.get(store.list_notes("a.pdf")[0]["id"])

        assert note["notes"] == "# 旧笔记"
        assert note["source"] == "a.pdf"
        assert note["requirements"] == ""
