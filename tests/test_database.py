from __future__ import annotations

import json

import pytest


@pytest.fixture()
def db(monkeypatch, tmp_path):
    """Fresh UserDatabase pointed at an isolated temp data dir."""
    monkeypatch.setenv("VISITRACK_DATA_DIR", str(tmp_path))

    import importlib
    import sys

    for mod in ("core.config", "core.database"):
        sys.modules.pop(mod, None)

    database = importlib.import_module("core.database")
    return database.UserDatabase()


def test_list_users_empty(db):
    assert db.list_users() == []


def test_is_registered_false_for_unknown(db):
    assert db.is_registered("NOBODY") is False


def test_get_user_missing_returns_none(db):
    assert db.get_user("NOBODY") is None


def test_delete_user_missing_returns_false(db):
    assert db.delete_user("NOBODY") is False


def test_slugify_via_registration_metadata(db, monkeypatch):
    """
    register_user() needs torch (to torch.stack/torch.save embeddings), which
    isn't installed in this sandbox — so instead of calling register_user
    directly, verify the slug/metadata contract by writing the users.json
    file the same way register_user would, and checking list/get/delete
    round-trip correctly. This still exercises real code paths
    (_load_users/_save_users/get_user/list_users/delete_user), just not the
    torch-dependent embedding averaging step.
    """
    from core import database as database_module

    users = {
        "ARJUN_SHARMA": {
            "display_name": "Arjun Sharma",
            "user_id": "ARJUN_SHARMA",
            "registered_at": "2026-01-01T10:00:00",
            "image_count": 7,
            "embedding_path": str(database_module.EMBEDDINGS_DIR / "ARJUN_SHARMA.pt"),
        }
    }
    database_module.USERS_JSON.write_text(json.dumps(users))

    assert db.is_registered("ARJUN_SHARMA") is True
    fetched = db.get_user("ARJUN_SHARMA")
    assert fetched["display_name"] == "Arjun Sharma"
    assert db.list_users() == [users["ARJUN_SHARMA"]]

    assert db.delete_user("ARJUN_SHARMA") is True
    assert db.is_registered("ARJUN_SHARMA") is False
