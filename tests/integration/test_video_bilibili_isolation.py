"""Tenant isolation for video jobs and Bilibili credentials.

Video jobs are per-owner files; Bilibili cookies are per-owner files with
hashed names.  Neither may be observable across sessions, and the legacy
single-user tenant (``owner_id=""``) is only visible to admins.
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from src.auth.store import reset_auth_store
from src.video import bilibili_auth, bilibili_mcp, store as video_store

PASSWORD = "correct horse battery"


@pytest.fixture
def auth_env(tmp_path, monkeypatch):
    monkeypatch.setenv("AUTH_ENABLED", "true")
    monkeypatch.setenv("AUTH_ALLOW_REGISTRATION", "false")
    monkeypatch.setenv("AUTH_DB_PATH", str(tmp_path / "auth.db"))
    monkeypatch.setenv("AUTH_BOOTSTRAP_USERNAME", "")
    monkeypatch.setenv("AUTH_BOOTSTRAP_PASSWORD", "")
    monkeypatch.setattr(video_store, "VIDEOS_DIR", tmp_path / "videos")
    secrets = tmp_path / "secrets"
    monkeypatch.setattr(bilibili_auth, "SECRETS_DIR", secrets)
    monkeypatch.setattr(bilibili_auth, "CREDENTIAL_FILE", secrets / "bilibili.json")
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


def _job(owner_id: str = "", name: str = "clip.mp4") -> dict:
    return video_store.create_job(name, ".mp4", owner_id=owner_id)


def _credentials() -> dict:
    return {
        "sessdata": "secret-sessdata",
        "bili_jct": "secret-jct",
        "dedeuserid": "42",
        "expires_at": 4102444800.0,  # 2100-01-01
        "saved_at": 0.0,
        "uname": "alice-bili",
    }


class TestVideoIsolation:
    def test_other_users_job_is_invisible_and_undeletable(self, auth_env):
        alice, bob, alice_id, _bob_id = _two_users()
        job = _job(alice_id)

        assert [j["id"] for j in alice.get("/api/videos").json()["videos"]] == [
            job["id"]
        ]
        assert bob.get("/api/videos").json()["videos"] == []

        # 404 rather than 403: ids are not an enumeration oracle.
        assert bob.get(f"/api/videos/{job['id']}").status_code == 404
        assert bob.get(f"/api/videos/{job['id']}/media").status_code == 404
        assert bob.delete(f"/api/videos/{job['id']}").status_code == 404
        assert bob.post(f"/api/videos/{job['id']}/transcribe").status_code == 404
        assert bob.post(f"/api/videos/{job['id']}/notes").status_code == 404

        # Alice's job is untouched and still readable by her.
        assert alice.get(f"/api/videos/{job['id']}").status_code == 200
        assert alice.delete(f"/api/videos/{job['id']}").status_code == 200

    def test_same_filename_can_back_jobs_for_both_users(self, auth_env):
        alice, bob, alice_id, bob_id = _two_users()
        _job(alice_id, "same.mp4")
        _job(bob_id, "same.mp4")

        alice_jobs = alice.get("/api/videos").json()["videos"]
        bob_jobs = bob.get("/api/videos").json()["videos"]
        assert len(alice_jobs) == len(bob_jobs) == 1
        assert alice_jobs[0]["id"] != bob_jobs[0]["id"]

    def test_legacy_job_is_admin_only(self, auth_env):
        alice, bob, _alice_id, _bob_id = _two_users()
        legacy = _job("")

        assert [j["id"] for j in alice.get("/api/videos").json()["videos"]] == [
            legacy["id"]
        ]
        assert bob.get("/api/videos").json()["videos"] == []
        assert bob.get(f"/api/videos/{legacy['id']}").status_code == 404


class TestBilibiliIsolation:
    def test_credentials_are_per_owner(self, auth_env):
        alice, bob, alice_id, bob_id = _two_users()
        bilibili_auth.save_credentials(_credentials(), owner_id=alice_id)

        assert alice.get("/api/bilibili/status").json()["logged_in"] is True
        assert bob.get("/api/bilibili/status").json()["logged_in"] is False
        assert bilibili_auth.mcp_env(bob_id) == {}

        # Bob logging out cannot clear Alice's session.
        assert bob.post("/api/bilibili/logout").status_code == 200
        assert alice.get("/api/bilibili/status").json()["logged_in"] is True

        assert alice.post("/api/bilibili/logout").status_code == 200
        assert alice.get("/api/bilibili/status").json()["logged_in"] is False

    def test_imported_video_belongs_to_importer(self, auth_env, monkeypatch):
        alice, bob, _alice_id, bob_id = _two_users()
        info = {
            "bvid": "BV1xx411c7mD",
            "title": "测试视频",
            "uploader": "up",
            "page": 1,
            "page_title": "P1",
            "pages": [{"page": 1, "title": "P1", "duration": 60.0}],
            "duration_s": 60.0,
            "source_url": "https://www.bilibili.com/video/BV1xx411c7mD/",
        }

        async def fake_fetch_video(target, page=None, *, owner_id=""):
            assert owner_id == bob_id
            return info

        monkeypatch.setattr(bilibili_mcp, "fetch_video", fake_fetch_video)

        created = bob.post(
            "/api/bilibili/import",
            json={"url": "https://www.bilibili.com/video/BV1xx411c7mD/"},
        )
        assert created.status_code == 200
        job_id = created.json()["id"]

        assert [j["id"] for j in bob.get("/api/videos").json()["videos"]] == [
            job_id
        ]
        assert alice.get("/api/videos").json()["videos"] == []
        assert alice.get(f"/api/videos/{job_id}").status_code == 404
