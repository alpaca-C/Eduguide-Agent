"""Direct visits and history-mode refreshes must open the right UI."""

import pytest
from fastapi.testclient import TestClient


@pytest.mark.parametrize("path", ["/qa", "/docs", "/videos", "/quiz", "/practice?quiz=demo"])
def test_frontend_deep_link(path):
    from src.api import app

    client = TestClient(app)
    page = client.get(path)
    assert page.status_code == 200
    assert '<div id="app">' in page.text
    assert page.content == client.get("/").content


def test_swagger_and_missing_paths_are_not_spa_routes(monkeypatch):
    from src.api import app

    monkeypatch.setenv("AUTH_ENABLED", "false")
    client = TestClient(app)
    assert "swagger-ui" in client.get("/api-docs").text
    assert client.get("/assets/missing.js").status_code == 404
    assert client.get("/api/unknown-endpoint").status_code == 404
