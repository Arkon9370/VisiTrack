import json
import os
import sqlite3
import subprocess
import sys


def test_import_legacy_and_restore(client, temp_data_dir, tmp_path):
    from backend.db import SessionLocal
    from backend.models import AttendanceEvent, ModelVersion, User
    from scripts.migrate_legacy import migrate_legacy
    from visitrack.maintenance import make_backup, restore_backup

    legacy = tmp_path / "legacy"
    legacy.mkdir()
    (legacy / "users.json").write_text(json.dumps({
        "LOCAL_PERSON": {"display_name": "Local Person", "registered_at": "2024-01-01T10:00:00"},
    }))
    logs = legacy / "attendance_logs"
    logs.mkdir()
    (logs / "2024-01-01.csv").write_text("date,time,user_id,display_name,event\n2024-01-01,09:02:00,LOCAL_PERSON,Local Person,LOGIN\n")

    assert migrate_legacy(legacy, "Asia/Kolkata") == (1, 1)
    assert migrate_legacy(legacy, "Asia/Kolkata") == (0, 0)
    with SessionLocal.begin() as db:
        assert db.query(User).one().needs_reenrollment is True
        assert db.query(AttendanceEvent).one().timestamp.isoformat() == "2024-01-01T03:32:00+00:00"
        model_directory = temp_data_dir / "models"
        model_directory.mkdir(exist_ok=True)
        model_file = model_directory / "fixture.pth"
        model_file.write_bytes(b"checkpoint bytes for archive test")
        db.add(ModelVersion(name="backup-test", checkpoint_path=str(model_file)))
    # The public launcher holds the lock while the app is active. The backup
    # reads a separate copy to verify SQLite and checkpoint path portability.
    from backend.db import engine

    engine.dispose()
    snapshot = tmp_path / "snapshot.zip"
    import pytest
    from filelock import FileLock, Timeout

    with pytest.raises(Timeout):
        make_backup(snapshot)
    with FileLock(temp_data_dir / ".separate.lock"):
        restored = tmp_path / "restored"
        # Simulate stopping the server and running the CLI against its SQLite file.
        with sqlite3.connect(temp_data_dir / "test.db") as app_db, sqlite3.connect(tmp_path / "offline.db") as offline:
            app_db.backup(offline)
        from dataclasses import replace
        from unittest.mock import patch

        from visitrack import maintenance

        offline_root = tmp_path / "offline-data"
        offline_root.mkdir()
        with patch.object(maintenance, "settings", replace(
            maintenance.settings, database_url=f"sqlite:///{tmp_path / 'offline.db'}", data_dir=offline_root,
        )):
            make_backup(snapshot)
        restore_backup(snapshot, restored)
    with sqlite3.connect(restored / "visitrack.db") as db:
        assert db.execute("select count(*) from attendance_events").fetchone()[0] == 1
        path = db.execute("select checkpoint_path from model_versions where name='backup-test'").fetchone()[0]
    from pathlib import Path

    assert Path(path).read_bytes() == model_file.read_bytes()
    assert Path(path).is_relative_to(restored)


def test_doctor_output_survives_a_legacy_code_page(tmp_path):
    env = {**os.environ, "PYTHONIOENCODING": "cp1252", "VISITRACK_DATA_DIR": str(tmp_path)}
    result = subprocess.run([sys.executable, "-m", "visitrack", "doctor"], capture_output=True, env=env, timeout=120)
    assert b"codec can't encode" not in result.stdout + result.stderr
    assert b"Baseline weights missing" in result.stdout
