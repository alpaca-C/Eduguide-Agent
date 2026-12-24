# Unit tests for src/video/store.py and timestamp formatting

from __future__ import annotations

import pytest

from src.video import store
from src.video.service import fmt_ts


@pytest.fixture(autouse=True)
def _temp_videos_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(store, "VIDEOS_DIR", tmp_path)
    yield tmp_path


class TestJobStore:
    def test_create_and_load_roundtrip(self):
        job = store.create_job("第一讲 数据库系统.mp4", ".mp4")
        assert (store.VIDEOS_DIR / job["id"] / "job.json").is_file()

        loaded = store.load_job(job["id"])
        assert loaded["title"] == "第一讲 数据库系统"
        assert loaded["source"] == "source.mp4"
        assert loaded["status"] == "uploaded"

    def test_save_job_persists_segments(self):
        job = store.create_job("clip.mp4", ".mp4")
        job["segments"] = [{"start": 0.0, "end": 1.5, "text": "你好"}]
        job["status"] = "transcribed"
        store.save_job(job)

        loaded = store.load_job(job["id"])
        assert loaded["status"] == "transcribed"
        assert loaded["segments"][0]["text"] == "你好"

    def test_rejects_path_traversal_ids(self):
        for bad in ("../etc", "abc", "A" * 12, "0" * 11, "0" * 12 + "/x"):
            with pytest.raises(KeyError):
                store.job_dir(bad)

    def test_summary_omits_transcript_body(self):
        job = store.create_job("clip.mp4", ".mp4")
        job["segments"] = [{"start": 0, "end": 1, "text": "x"}]
        job["text"] = "x"
        job["notes"] = "long notes"
        summary = store.summary(job)
        assert "segments" not in summary
        assert "text" not in summary
        assert "notes" not in summary
        assert summary["title"] == "clip"

    def test_list_and_delete(self):
        first = store.create_job("a.mp4", ".mp4")
        second = store.create_job("b.mp3", ".mp3")
        assert {j["id"] for j in store.list_jobs()} == {first["id"], second["id"]}

        store.delete_job(first["id"])
        assert [j["id"] for j in store.list_jobs()] == [second["id"]]
        with pytest.raises(KeyError):
            store.load_job(first["id"])


class TestTimestampFormatting:
    @pytest.mark.parametrize(
        ("seconds", "expected"),
        [
            (0, "00:00"),
            (5, "00:05"),
            (65, "01:05"),
            (3723, "01:02:03"),
            (-3, "00:00"),
        ],
    )
    def test_fmt_ts(self, seconds, expected):
        assert fmt_ts(seconds) == expected
