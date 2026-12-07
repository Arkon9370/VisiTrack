from __future__ import annotations


def test_health(client):
    r = client.get("/api/v1/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert "ml_stack_available" in body


def test_users_empty_initially(client, admin_headers):
    r = client.get("/api/v1/users", headers=admin_headers)
    assert r.status_code == 200
    assert r.json() == []


def test_get_missing_user_404(client, admin_headers):
    r = client.get("/api/v1/users/does-not-exist", headers=admin_headers)
    assert r.status_code == 404


def test_recognition_endpoints_503_without_ml_stack(client, monkeypatch, admin_headers):
    """
    On a machine without torch/facenet-pytorch installed (this sandbox),
    recognition endpoints must fail loudly with 503, not a bare 500/ImportError.
    """
    from backend import recognition_service as rs

    monkeypatch.setattr(rs, "ml_stack_available", lambda: False)

    r = client.post(
        "/api/v1/recognition/register",
        headers=admin_headers,
        data={"display_name": "Jane Doe"},
        files=[("images", ("a.jpg", b"fake-bytes", "image/jpeg"))],
    )
    assert r.status_code == 503

    r = client.post(
        "/api/v1/recognition/identify",
        headers=admin_headers,
        files={"image": ("a.jpg", b"fake-bytes", "image/jpeg")},
    )
    assert r.status_code == 503

    r = client.post(
        "/api/v1/attendance/login",
        files={"image": ("a.jpg", b"fake-bytes", "image/jpeg")},
    )
    assert r.status_code == 503


def test_admin_login_and_rbac(client):
    from backend.db import SessionLocal
    from backend.models import AdminUser
    from backend.security import hash_password

    db = SessionLocal()
    db.add(AdminUser(username="root", password_hash=hash_password("s3cret!"), role="ADMIN"))
    db.commit()
    db.close()

    r = client.post("/api/v1/auth/admin/login", json={"username": "root", "password": "wrong"})
    assert r.status_code == 401

    r = client.post("/api/v1/auth/admin/login", json={"username": "root", "password": "s3cret!"})
    assert r.status_code == 200
    token = r.json()["access_token"]

    # No token -> protected admin-only delete endpoint rejects.
    r = client.delete("/api/v1/users/some-id")
    assert r.status_code == 401

    # With a valid admin token, a nonexistent user 404s (not 401/403) --
    # proves the token was accepted and the RBAC check passed.
    r = client.delete("/api/v1/users/some-id", headers={"Authorization": f"Bearer {token}"})
    assert r.status_code == 404


def test_manager_role_cannot_delete_user(client):
    """RBAC: a MANAGER-role admin must not be able to hit an ADMIN-only endpoint."""
    from backend.db import SessionLocal
    from backend.models import AdminUser
    from backend.security import hash_password

    db = SessionLocal()
    db.add(AdminUser(username="mgr", password_hash=hash_password("pw12345"), role="MANAGER"))
    db.commit()
    db.close()

    r = client.post("/api/v1/auth/admin/login", json={"username": "mgr", "password": "pw12345"})
    token = r.json()["access_token"]

    r = client.delete("/api/v1/users/some-id", headers={"Authorization": f"Bearer {token}"})
    assert r.status_code == 403


def test_attendance_today_empty(client, admin_headers):
    r = client.get("/api/v1/attendance/today", headers=admin_headers)
    assert r.status_code == 200
    assert r.json() == []


def test_attendance_history_unknown_user_404(client, admin_headers):
    r = client.get("/api/v1/attendance/does-not-exist", headers=admin_headers)
    assert r.status_code == 404
