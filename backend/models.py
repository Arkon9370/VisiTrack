"""
backend/models.py
------------------
Relational schema replacing the original JSON/CSV persistence for the
production-style deployment.

Design notes
------------
- Raw face embeddings are stored as bytes (a float32 numpy buffer) in
  `face_embeddings`, in their own table separate from `users`, so access
  can be scoped/audited independently of general user metadata, and so a
  future migration to pgvector only touches this one table.
- `attendance_events` is treated as an append-only audit trail: rows are
  never mutated or deleted by normal application logic (see
  backend/routers/attendance.py), only inserted, mirroring the original
  CSV log's append-only behaviour but with real transactions instead of
  unguarded file appends.
- `authentication_events` separately logs every recognition ATTEMPT
  (including failures/unknowns/spoof rejections), not just successful
  attendance events — useful for security review and for measuring
  real-world FAR/FRR later.
- `admin_users` is completely separate from biometric `users`: biometric
  identity (a face) is never sufficient by itself to access admin
  endpoints (see SECURITY.md).
"""

from __future__ import annotations

import uuid
from datetime import datetime

from sqlalchemy import (
    JSON,
    Boolean,
    Float,
    ForeignKey,
    LargeBinary,
    String,
    false,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from .clock import UTCDateTime, utc_now
from .db import Base


def _uuid() -> str:
    return str(uuid.uuid4())


class User(Base):
    """A biometrically-enrolled person (attendance subject, not an admin account)."""

    __tablename__ = "users"

    id: Mapped[str] = mapped_column(String, primary_key=True, default=_uuid)
    display_name: Mapped[str] = mapped_column(String, nullable=False)
    slug: Mapped[str] = mapped_column(String, index=True, nullable=False)  # normalised name, may repeat
    employee_id: Mapped[str | None] = mapped_column(String, unique=True, index=True)
    created_at: Mapped[datetime] = mapped_column(UTCDateTime, default=utc_now)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True)

    consent_at: Mapped[datetime | None] = mapped_column(UTCDateTime)
    training_opt_in: Mapped[bool] = mapped_column(Boolean, default=False, server_default=false())
    needs_reenrollment: Mapped[bool] = mapped_column(Boolean, default=False, server_default=false())

    embeddings: Mapped[list[FaceEmbeddingRecord]] = relationship(
        back_populates="user", cascade="all, delete-orphan"
    )


class FaceEmbeddingRecord(Base):
    """One stored embedding per user (the mean/enrolled embedding, or a prototype)."""

    __tablename__ = "face_embeddings"

    id: Mapped[str] = mapped_column(String, primary_key=True, default=_uuid)
    user_id: Mapped[str] = mapped_column(ForeignKey("users.id"), nullable=False, index=True)
    vector: Mapped[bytes] = mapped_column(LargeBinary, nullable=False)  # float32[dim], little-endian
    dim: Mapped[int] = mapped_column(default=512)
    model_version: Mapped[str] = mapped_column(String, nullable=False)
    source_image_count: Mapped[int] = mapped_column(default=0)
    created_at: Mapped[datetime] = mapped_column(UTCDateTime, default=utc_now)

    user: Mapped[User] = relationship(back_populates="embeddings")


class AttendanceEvent(Base):
    """Append-only LOGIN/LOGOUT/AUTO_LOGOUT record. Never mutated after insert."""

    __tablename__ = "attendance_events"

    id: Mapped[str] = mapped_column(String, primary_key=True, default=_uuid)
    user_id: Mapped[str] = mapped_column(ForeignKey("users.id"), nullable=False, index=True)
    event: Mapped[str] = mapped_column(String, nullable=False)  # LOGIN | LOGOUT | AUTO_LOGOUT
    similarity: Mapped[float] = mapped_column(Float, nullable=True)
    model_version: Mapped[str] = mapped_column(String, nullable=True)
    timestamp: Mapped[datetime] = mapped_column(UTCDateTime, default=utc_now, index=True)


class AuthenticationEvent(Base):
    """Every recognition ATTEMPT (success, unknown, low-quality, spoof-rejected)."""

    __tablename__ = "authentication_events"

    id: Mapped[str] = mapped_column(String, primary_key=True, default=_uuid)
    user_id: Mapped[str] = mapped_column(ForeignKey("users.id"), nullable=True, index=True)
    status: Mapped[str] = mapped_column(String, nullable=False)  # success | unknown | low_quality | spoof_rejected | no_face
    similarity: Mapped[float] = mapped_column(Float, nullable=True)
    threshold: Mapped[float] = mapped_column(Float, nullable=True)
    model_version: Mapped[str] = mapped_column(String, nullable=True)
    detail: Mapped[dict] = mapped_column(JSON, nullable=True)
    timestamp: Mapped[datetime] = mapped_column(UTCDateTime, default=utc_now, index=True)


class AdminUser(Base):
    """Application/admin login — deliberately independent of biometric identity."""

    __tablename__ = "admin_users"

    id: Mapped[str] = mapped_column(String, primary_key=True, default=_uuid)
    username: Mapped[str] = mapped_column(String, unique=True, index=True, nullable=False)
    password_hash: Mapped[str] = mapped_column(String, nullable=False)
    role: Mapped[str] = mapped_column(String, default="ADMIN")  # ADMIN | MANAGER | USER
    created_at: Mapped[datetime] = mapped_column(UTCDateTime, default=utc_now)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True)


class AuditLog(Base):
    """Generic administrative-action audit trail (user deletion, threshold changes, etc.)."""

    __tablename__ = "audit_logs"

    id: Mapped[str] = mapped_column(String, primary_key=True, default=_uuid)
    actor: Mapped[str] = mapped_column(String, nullable=False)  # admin username or "system"
    action: Mapped[str] = mapped_column(String, nullable=False)
    target: Mapped[str] = mapped_column(String, nullable=True)
    detail: Mapped[dict] = mapped_column(JSON, nullable=True)
    timestamp: Mapped[datetime] = mapped_column(UTCDateTime, default=utc_now)


class ModelVersion(Base):
    """Registry of embedding-model checkpoints, so events can reference which model produced them."""

    __tablename__ = "model_versions"

    id: Mapped[str] = mapped_column(String, primary_key=True, default=_uuid)
    name: Mapped[str] = mapped_column(String, unique=True, nullable=False)
    checkpoint_path: Mapped[str] = mapped_column(String, nullable=True)
    embedding_dim: Mapped[int] = mapped_column(default=512)
    threshold: Mapped[float] = mapped_column(Float, nullable=True)
    metrics: Mapped[dict | None] = mapped_column(JSON)
    training_dataset: Mapped[str] = mapped_column(String, nullable=True)
    git_commit: Mapped[str] = mapped_column(String, nullable=True)
    created_at: Mapped[datetime] = mapped_column(UTCDateTime, default=utc_now)


class AppState(Base):
    __tablename__ = "app_state"

    key: Mapped[str] = mapped_column(String, primary_key=True)
    value: Mapped[dict] = mapped_column(JSON, nullable=False)


class FaceCrop(Base):
    __tablename__ = "face_crops"

    id: Mapped[str] = mapped_column(String, primary_key=True, default=_uuid)
    user_id: Mapped[str] = mapped_column(ForeignKey("users.id"), index=True)
    image: Mapped[bytes] = mapped_column(LargeBinary)
    created_at: Mapped[datetime] = mapped_column(UTCDateTime, default=utc_now)


class Job(Base):
    __tablename__ = "jobs"

    id: Mapped[str] = mapped_column(String, primary_key=True, default=_uuid)
    kind: Mapped[str] = mapped_column(String, index=True)
    status: Mapped[str] = mapped_column(String, default="queued", index=True)
    name: Mapped[str] = mapped_column(String)
    actor: Mapped[str] = mapped_column(String)
    params: Mapped[dict] = mapped_column(JSON)
    result: Mapped[dict | None] = mapped_column(JSON)
    progress: Mapped[float] = mapped_column(Float, default=0)
    created_at: Mapped[datetime] = mapped_column(UTCDateTime, default=utc_now)
    started_at: Mapped[datetime | None] = mapped_column(UTCDateTime)
    ended_at: Mapped[datetime | None] = mapped_column(UTCDateTime)
    log_path: Mapped[str] = mapped_column(String)
    error: Mapped[str | None] = mapped_column(String)
    attempt: Mapped[str | None] = mapped_column(String)
