"""Rules that keep one enrollment equal to one real person."""

import io

import numpy as np
import pytest
from PIL import Image


def photo(person: int):
    """A placeholder photo. The red channel says who the stubbed recogniser will see."""
    stream = io.BytesIO()
    Image.new("RGB", (40, 40), (person, 0, 0)).save(stream, "PNG")
    return ("images", ("photo.png", stream.getvalue(), "image/png"))


@pytest.fixture()
def enroll(temp_data_dir, monkeypatch, request):
    monkeypatch.setenv("VISITRACK_MOCK_ML", "1")
    monkeypatch.setenv("LIVENESS_ENABLED", "0")
    client = request.getfixturevalue("client")
    headers = request.getfixturevalue("admin_headers")
    from backend import recognition_service

    def assess(image, model, config):
        vector = np.zeros(512, dtype=np.float32)
        vector[image.getpixel((0, 0))[0]] = 1
        return vector, {"face_detected": True, "pose": None, "reasons": []}, None

    monkeypatch.setattr(recognition_service, "assess_and_embed", assess)

    def register(name, people, **fields):
        return client.post("/api/v1/recognition/register", headers=headers,
                           data={"display_name": name, "consent": "true", **fields},
                           files=[photo(person) for person in people])

    register.client, register.headers = client, headers
    return register


def test_photos_of_different_people_are_rejected(enroll):
    mixed = enroll("Mixed Group", [1, 1, 1, 2, 2, 2, 3, 3, 3])
    assert mixed.status_code == 422
    assert "one person" in mixed.json()["detail"]
    odd = enroll("One Stray", [1, 1, 1, 2, 1])
    assert odd.status_code == 422
    assert "Photo 4 " in odd.json()["detail"]
    assert enroll.client.get("/api/v1/users", headers=enroll.headers).json() == []


def test_same_face_cannot_be_enrolled_twice(enroll):
    first = enroll("First Name", [7] * 3)
    assert first.status_code == 201
    second = enroll("Second Alias", [7] * 3)
    assert second.status_code == 409
    assert second.json()["detail"]["code"] == "duplicate_face"
    assert "First Name" in second.json()["detail"]["message"]
    assert enroll("First Name", [7] * 3, user_id=first.json()["user_id"]).status_code == 201
    assert enroll("Identical Twin", [7] * 3, confirm_different_person="true").status_code == 201
    audit = enroll.client.get("/api/v1/admin/logs/audit?filter=enroll", headers=enroll.headers).json()
    assert audit[0]["detail"]["confirmed_different_from"] == first.json()["user_id"]


def test_shared_names_need_an_employee_id(enroll):
    assert enroll("Amit Kumar", [1] * 3).status_code == 201
    assert enroll("amit  kumar", [2] * 3).status_code == 409
    assert enroll("Amit Kumar", [2] * 3, employee_id=" E-2 ").status_code == 201
    taken = enroll("Someone Else", [3] * 3, employee_id="e-2")
    assert taken.status_code == 409
    people = {row["employee_id"]: row for row in enroll.client.get("/api/v1/users", headers=enroll.headers).json()}
    assert set(people) == {None, "E-2"}
    update = enroll.client.patch(f"/api/v1/users/{people[None]['id']}?employee_id=E-1", headers=enroll.headers)
    assert update.json()["employee_id"] == "E-1"
    assert update.json()["is_active"] is True
    removed = enroll.client.patch(f"/api/v1/users/{people['E-2']['id']}?employee_id=", headers=enroll.headers)
    assert removed.status_code == 409


def test_re_enrolling_keeps_the_employee_id(enroll):
    user = enroll("Asha", [4] * 3, employee_id="E-9").json()["user_id"]
    assert enroll("Asha", [4] * 3, user_id=user).status_code == 201
    assert enroll.client.get(f"/api/v1/users/{user}", headers=enroll.headers).json()["employee_id"] == "E-9"


def test_indian_names_keep_their_vowel_signs(enroll):
    assert enroll("राम", [1] * 3).status_code == 201
    assert enroll("रमी", [2] * 3).status_code == 201
    assert enroll("অর্ক", [3] * 3).status_code == 201
    assert enroll("राम", [4] * 3).status_code == 409
    assert enroll("🙂", [5] * 3).status_code == 422


def test_report_dates_at_the_calendar_limits(client, admin_headers):
    for query in ("start=9999-12-31&end=9999-12-31", "start=0001-01-01&end=0001-01-01"):
        assert client.get(f"/api/v1/admin/reports?{query}", headers=admin_headers).status_code == 422
    assert client.get("/api/v1/attendance/history?end_date=9999-12-31", headers=admin_headers).status_code == 422


def test_kiosk_socket_answers_a_text_message(client):
    token = client.post("/api/v1/kiosk/session/check-in").json()["token"]
    with client.websocket_connect(f"/api/v1/kiosk/stream/check-in/{token}",
                                  headers={"origin": "http://testserver"}) as socket:
        socket.send_text("hello")
        assert socket.receive_json()["status"] == "error"


def test_employee_id_migration_keeps_people(tmp_path):
    import sqlite3

    from alembic import command
    from alembic.config import Config
    from sqlalchemy import create_engine

    config = Config()
    config.set_main_option("script_location", "backend/migrations")
    engine = create_engine(f"sqlite:///{tmp_path / 'old.db'}")

    def migrate(step, revision):
        with engine.begin() as connection:
            config.attributes["connection"] = connection
            step(config, revision)

    migrate(command.upgrade, "003")
    insert = "insert into users (id, display_name, slug, created_at, is_active) values (?, 'Asha', 'ASHA', '2026-01-01', 1)"
    with sqlite3.connect(tmp_path / "old.db") as db:
        db.execute(insert, ("a",))
    migrate(command.upgrade, "head")
    with sqlite3.connect(tmp_path / "old.db") as db:
        assert db.execute("select id, employee_id from users").fetchall() == [("a", None)]
        db.execute(insert, ("b",))
        db.execute("update users set employee_id = 'E1' where id = 'a'")
        with pytest.raises(sqlite3.IntegrityError):
            db.execute("update users set employee_id = 'E1' where id = 'b'")
        db.execute("delete from users where id = 'b'")
    migrate(command.downgrade, "003")
    engine.dispose()
