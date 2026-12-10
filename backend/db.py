"""
backend/db.py
--------------
SQLAlchemy engine/session wiring. Defaults to a local SQLite file
(`DATABASE_URL` unset) so the backend runs with zero external services for
local development/demoing. Point `DATABASE_URL` at Postgres
(`postgresql+psycopg2://...`) for the docker-compose / production setup —
no code changes needed, SQLAlchemy + Alembic work against both.
"""

from __future__ import annotations

from collections.abc import Generator

from sqlalchemy import create_engine, inspect
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from core.config import settings
from visitrack.resources import resource_path

connect_args = {"check_same_thread": False} if settings.database_url.startswith("sqlite") else {}
engine = create_engine(settings.database_url, connect_args=connect_args)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


class Base(DeclarativeBase):
    pass


def get_db() -> Generator[Session, None, None]:
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def init_db() -> None:
    from alembic import command
    from alembic.config import Config

    from . import models  # noqa: F401

    settings.data_dir.mkdir(parents=True, exist_ok=True)
    cfg = Config()
    cfg.set_main_option("script_location", str(resource_path("backend", "migrations")))
    with engine.begin() as connection:
        cfg.attributes["connection"] = connection
        tables = set(inspect(connection).get_table_names())
        original = {"users", "face_embeddings", "attendance_events", "authentication_events",
                    "admin_users", "audit_logs", "model_versions"}
        if "alembic_version" not in tables and tables & original:
            if not original <= tables:
                raise RuntimeError("The existing ledger schema is incomplete. Restore a working database.")
            command.stamp(cfg, "001")
        command.upgrade(cfg, "head")
