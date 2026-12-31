from datetime import date, datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import pytest


@pytest.mark.parametrize(
    ("zone", "day", "start", "hours"),
    [
        ("Asia/Kolkata", date(2025, 1, 2), datetime(2025, 1, 1, 18, 30, tzinfo=timezone.utc), 24),
        ("America/New_York", date(2025, 3, 9), datetime(2025, 3, 9, 5, tzinfo=timezone.utc), 23),
        ("America/New_York", date(2025, 11, 2), datetime(2025, 11, 2, 4, tzinfo=timezone.utc), 25),
    ],
)
def test_report_calendar_days(client, admin_headers, monkeypatch, zone, day, start, hours):
    from backend.db import SessionLocal
    from backend.models import AttendanceEvent, User
    from backend.routers import attendance

    monkeypatch.setattr(attendance, "local_zone", lambda _override: ZoneInfo(zone))
    with SessionLocal.begin() as db:
        person = User(display_name="Example", slug="EXAMPLE")
        db.add(person)
        db.flush()
        for timestamp in (start - timedelta(seconds=1), start, start + timedelta(hours=hours)):
            db.add(AttendanceEvent(user_id=person.id, event="LOGIN", timestamp=timestamp))
    response = client.get(
        "/api/v1/attendance/history",
        params={"start_date": day.isoformat(), "end_date": day.isoformat()},
        headers=admin_headers,
    )
    assert response.status_code == 200
    assert [datetime.fromisoformat(row["timestamp"].replace("Z", "+00:00")) for row in response.json()] == [start]
    monkeypatch.setattr(attendance, "utc_now", lambda: start)
    today = client.get("/api/v1/attendance/today", headers=admin_headers)
    assert today.json() == response.json()


def test_admin_routes_and_first_run(client):
    for path in ("/users", "/users/unknown", "/attendance/today", "/attendance/history", "/attendance/unknown"):
        assert client.get(f"/api/v1{path}").status_code == 401
    for action in ("register", "identify", "verify"):
        assert client.post(f"/api/v1/recognition/{action}").status_code == 401
    assert client.get("/api/v1/auth/setup").json() == {"required": True}
    credentials = {"username": "owner", "password": "long-local-password"}
    assert client.post("/api/v1/auth/setup", json=credentials).status_code == 201
    assert client.post("/api/v1/auth/setup", json=credentials).status_code == 409
    for _ in range(5):
        assert client.post("/api/v1/auth/admin/login", json={**credentials, "password": "wrong"}).status_code == 401
    assert client.post("/api/v1/auth/admin/login", json=credentials).status_code == 429


def test_mock_kiosk_enrollment_report_and_erase(temp_data_dir, monkeypatch, request):
    import io

    import numpy as np
    from cryptography.fernet import Fernet
    from PIL import Image

    monkeypatch.setenv("VISITRACK_MOCK_ML", "1")
    monkeypatch.setenv("LIVENESS_ENABLED", "0")
    monkeypatch.setenv("VISITRACK_ENCRYPTION_KEY", Fernet.generate_key().decode())
    monkeypatch.setenv("TEMPORAL_VOTE_WINDOW", "2")
    client = request.getfixturevalue("client")
    headers = request.getfixturevalue("admin_headers")
    from backend.db import SessionLocal
    from backend.models import FaceCrop, FaceEmbeddingRecord
    from backend.routers import kiosk
    from backend.runtime import unseal

    ticks = iter(range(10, 40))
    monkeypatch.setattr(kiosk, "monotonic", lambda: next(ticks))
    picture = io.BytesIO()
    Image.fromarray(np.random.default_rng(5).integers(30, 220, (160, 160, 3), dtype=np.uint8)).save(
        picture, format="PNG",
    )
    image = ("frame.png", picture.getvalue(), "image/png")
    enrollment = client.post(
        "/api/v1/recognition/register", headers=headers,
        data={"display_name": "Camera Test", "consent": "true", "store_crops": "true"},
        files=[("images", image)] * 3,
    )
    assert enrollment.status_code == 201, enrollment.text
    user = enrollment.json()["user_id"]
    with SessionLocal() as db:
        vectors = db.query(FaceEmbeddingRecord).all()
        assert len(vectors) == 3
        assert all(record.vector.startswith(b"VT1\0") and len(unseal(record.vector)) == 2048 for record in vectors)
        crop = db.query(FaceCrop).first()
        assert crop.image.startswith(b"VT1\0")
        assert unseal(crop.image).startswith(b"\x89PNG")
    for action in ("check-in", "check-out"):
        token = client.post(f"/api/v1/kiosk/session/{action}").json()["token"]
        with client.websocket_connect(f"/api/v1/kiosk/stream/{action}/{token}",
                                      headers={"origin": "http://testserver"}) as socket:
            socket.send_bytes(image[1])
            assert socket.receive_json()["status"] == "verifying"
            socket.send_bytes(image[1])
            assert socket.receive_json()["status"] == "success"
    report = client.get("/api/v1/admin/reports?format=csv", headers=headers)
    assert report.status_code == 200
    assert "Camera Test,LOGIN" in report.text
    assert "Camera Test,LOGOUT" in report.text
    assert client.get("/api/v1/admin/reports?format=xlsx", headers=headers).content.startswith(b"PK")
    assert client.get("/api/v1/admin/dashboard", headers=headers).json()["present"] == 1
    assert client.delete(f"/api/v1/users/{user}", headers=headers).status_code == 204
    with SessionLocal() as db:
        assert db.query(FaceCrop).count() == 0
        assert db.query(FaceEmbeddingRecord).count() == 0


def test_system_zone_falls_back_to_india(client, monkeypatch):
    from backend import clock

    monkeypatch.setattr(clock, "get_localzone_name", lambda: None)
    assert clock.local_zone().key == "Asia/Kolkata"


def test_liveness_required_for_enrollment_and_kiosk(temp_data_dir, monkeypatch, request):
    import io

    import numpy as np
    from PIL import Image

    monkeypatch.setenv("VISITRACK_MOCK_ML", "1")
    monkeypatch.setenv("LIVENESS_ENABLED", "1")
    monkeypatch.setenv("TEMPORAL_VOTE_WINDOW", "2")
    client = request.getfixturevalue("client")
    headers = request.getfixturevalue("admin_headers")
    from backend import capture, recognition_service
    from backend.routers import kiosk

    monkeypatch.setattr(capture, "choice", lambda choices: "turn_left")
    clock = iter(range(10, 40))
    monkeypatch.setattr(kiosk, "monotonic", lambda: next(clock))

    def frame(yaw_key):
        image = io.BytesIO()
        Image.new("RGB", (50, 50), (yaw_key, 0, 0)).save(image, "PNG")
        return ("frame.png", image.getvalue(), "image/png")

    def assess(image, model, config):
        score = np.zeros(512, dtype=np.float32)
        score[0] = 1
        return score, {
            "face_detected": True, "pose": {"yaw": -float(image.getpixel((0, 0))[0]), "pitch": 0, "roll": 0},
            "reasons": [],
        }, None

    monkeypatch.setattr(recognition_service, "assess_and_embed", assess)
    session = client.post("/api/v1/recognition/enrollment-session", headers=headers).json()
    assert session["challenge"] == "turn_left"
    data = {"display_name": "Live subject", "consent": True, "capture_token": session["capture_token"]}
    front, turned = frame(0), frame(20)
    denied = client.post("/api/v1/recognition/register", headers=headers, data=data,
                         files=[("images", front)] * 3)
    assert denied.status_code == 422
    approved = client.post("/api/v1/recognition/register", headers=headers, data=data,
                           files=[("images", item) for item in (front, turned, front)])
    assert approved.status_code == 201, approved.text
    token = client.post("/api/v1/kiosk/session/check-in").json()["token"]
    with client.websocket_connect(f"/api/v1/kiosk/stream/check-in/{token}",
                                  headers={"origin": "http://testserver"}) as socket:
        socket.send_bytes(front[1])
        assert socket.receive_json()["status"] == "liveness_required"
        # Swapping straight to a turned photo is a jump, so it does not count as a turn.
        socket.send_bytes(turned[1])
        assert socket.receive_json()["status"] == "liveness_required"
        for yaw in (10, 0, 10):
            socket.send_bytes(frame(yaw)[1])
            assert socket.receive_json()["status"] == "liveness_required"
        socket.send_bytes(turned[1])
        assert socket.receive_json()["status"] == "success"


def test_production_rejects_placeholder_and_local_key_persists(client, temp_data_dir, monkeypatch):
    from dataclasses import replace

    from backend import security

    key_path = temp_data_dir / ".jwt-secret"
    original = security.signing_secret()
    assert len(original) >= 32
    assert key_path.read_text() == original
    security.signing_secret.cache_clear()
    assert security.signing_secret() == original
    monkeypatch.setattr(security, "settings", replace(security.settings, env="production", jwt_secret="dev-secret-change-me"))
    security.signing_secret.cache_clear()
    with pytest.raises(RuntimeError, match="Replace the default"):
        security.signing_secret()
