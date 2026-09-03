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

from sqlalchemy import create_engine
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from core.config import settings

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
    """Create tables if they don't exist. A real deployment should use
    Alembic migrations (see backend/alembic/) instead of this for anything
    past local development, so schema changes are tracked and reversible."""
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    Base.metadata.create_all(bind=engine)
