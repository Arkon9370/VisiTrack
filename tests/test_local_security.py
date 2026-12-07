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

    monkeypatch.setattr(attendance, "local_zone", lambda: ZoneInfo(zone))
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
