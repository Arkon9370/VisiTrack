from __future__ import annotations

import tempfile
from pathlib import Path

import pytest


@pytest.fixture()
def temp_data_dir(monkeypatch):
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        monkeypatch.setenv("VISITRACK_DATA_DIR", str(tmp_path))
        monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'test.db'}")
        yield tmp_path


@pytest.fixture()
def client(temp_data_dir):
    """
    A FastAPI TestClient with a fresh SQLite DB per test.

    Settings are resolved once at import time (core.config.settings is a
    module-level singleton), so we must reload the config + db + app
    modules *after* setting the env vars above, rather than relying on
    a prior import.
    """
    import sys

    for mod in list(sys.modules):
        if mod == "core.config" or mod.startswith("backend.") or mod in {"training.data", "training.train", "core.embedder", "core.detector", "core.device"}:
            del sys.modules[mod]

    from fastapi.testclient import TestClient

    from backend.main import app  # re-imported fresh, picks up the env vars

    with TestClient(app) as c:
        yield c


@pytest.fixture()
def admin_headers(client):
    response = client.post("/api/v1/auth/setup", json={"username": "owner", "password": "long-local-password"})
    assert response.status_code == 201
    return {"Authorization": f"Bearer {response.json()['access_token']}"}
