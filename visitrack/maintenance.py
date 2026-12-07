"""Offline SQLite and model backups."""

from __future__ import annotations

import json
import re
import shutil
import sqlite3
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

from filelock import FileLock
from sqlalchemy.engine import make_url

from core.config import settings


def _database_path() -> Path:
    url = make_url(settings.database_url)
    database = url.database
    if url.get_backend_name() != "sqlite" or not database or database == ":memory:":
        raise ValueError("Backup supports a local SQLite file. Use PostgreSQL tools for a PostgreSQL database.")
    return Path(database).resolve()


def make_backup(destination: Path, include_datasets: bool = False) -> None:
    source = _database_path()
    root = settings.data_dir.resolve()
    if not source.is_file():
        raise ValueError("The local database does not exist yet.")
    if destination.exists():
        raise ValueError("Backup destination already exists.")
    destination = destination.resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(root / ".server.lock", timeout=0), TemporaryDirectory(dir=destination.parent) as temp:
        directory = Path(temp)
        db_copy = directory / "visitrack.db"
        with sqlite3.connect(f"{source.as_uri()}?mode=ro", uri=True) as database, sqlite3.connect(db_copy) as target:
            database.backup(target)
            checkpoints = target.execute(
                "select id, checkpoint_path from model_versions where checkpoint_path is not null",
            ).fetchall()
        archive_path = directory / "backup.zip"
        with ZipFile(archive_path, "w", ZIP_DEFLATED) as archive:
            archive.write(db_copy, "visitrack.db")
            included = set()
            for folder in ("models", "datasets") if include_datasets else ("models",):
                for path in sorted((root / folder).rglob("*")):
                    if path.is_file() and not path.is_symlink() and not path.name.endswith(".partial"):
                        relative = path.relative_to(root).as_posix()
                        if path.resolve().is_relative_to(root):
                            archive.write(path, relative)
                            included.add(relative)
            paths = {}
            for model_id, filename in checkpoints:
                checkpoint = Path(filename).resolve()
                if not checkpoint.is_file():
                    raise ValueError(f"Restore the missing registered checkpoint before backup: {checkpoint}")
                relative_path = (
                    checkpoint.relative_to(root).as_posix()
                    if checkpoint.is_relative_to(root) and checkpoint.relative_to(root).parts[0] == "models"
                    else f"models/restored/{model_id}.pth"
                )
                if relative_path not in included:
                    archive.write(checkpoint, relative_path)
                    included.add(relative_path)
                paths[model_id] = relative_path
            archive.writestr("backup.json", json.dumps({
                "format": 1, "models": paths, "model_version": settings.model_version,
                "datasets_included": include_datasets,
            }, indent=2))
        archive_path.replace(destination)


def restore_backup(source: Path, destination: Path) -> None:
    target = destination.resolve()
    if target.exists() and (not target.is_dir() or any(target.iterdir())):
        raise ValueError("Restore requires an empty or new data directory.")
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as temp, ZipFile(source) as archive:
        stage = Path(temp) / "restored"
        stage.mkdir()
        seen = set()
        for entry in archive.infolist():
            name = PurePosixPath(entry.filename)
            if name.is_absolute() or ".." in name.parts or "\\" in entry.filename or ":" in entry.filename:
                raise ValueError("The backup contains an invalid file path.")
            if not name.parts or entry.filename in seen or (
                entry.filename not in {"backup.json", "visitrack.db"} and name.parts[0] not in {"models", "datasets"}
            ):
                raise ValueError("Unexpected or duplicate file in backup.")
            seen.add(entry.filename)
            path = stage.joinpath(*name.parts)
            if entry.is_dir():
                path.mkdir(parents=True, exist_ok=True)
            else:
                path.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(entry) as incoming, path.open("xb") as output:
                    shutil.copyfileobj(incoming, output)
        manifest = json.loads((stage / "backup.json").read_text())
        if manifest.get("format") != 1:
            raise ValueError("Unsupported backup format.")
        with sqlite3.connect(stage / "visitrack.db") as database:
            if database.execute("pragma integrity_check").fetchone()[0] != "ok":
                raise ValueError("The backup database failed integrity checks.")
            for model_id, relative in manifest["models"].items():
                path = (stage / relative).resolve()
                if not path.is_relative_to(stage / "models") or not path.is_file():
                    raise ValueError("The backup is missing a registered model.")
                database.execute(
                    "update model_versions set checkpoint_path=? where id=?",
                    (str(target / relative), model_id),
                )
            database.execute(
                "update jobs set status='interrupted', error='Job artifacts are not included in this backup' "
                "where status in ('queued', 'running', 'cancelling')",
            )
        model_version = manifest.get("model_version")
        if model_version and model_version != "facenet-vggface2-baseline":
            if not re.fullmatch(r"[a-zA-Z0-9_.-]+", model_version):
                raise ValueError("Invalid model version in backup settings.")
            (stage / ".env").write_text(f"MODEL_VERSION={model_version}\n", encoding="utf-8")
        if target.exists():
            target.rmdir()
        stage.replace(target)
