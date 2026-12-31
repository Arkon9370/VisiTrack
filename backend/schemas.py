from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field


class UserOut(BaseModel):
    id: str
    display_name: str
    slug: str
    employee_id: str | None = None
    created_at: datetime
    is_active: bool
    consent_at: datetime | None = None
    needs_reenrollment: bool = False
    training_opt_in: bool = False

    model_config = ConfigDict(from_attributes=True)


class AttendanceEventOut(BaseModel):
    id: str
    user_id: str
    event: str
    similarity: float | None
    model_version: str | None
    timestamp: datetime

    model_config = ConfigDict(from_attributes=True)


class RecognitionResult(BaseModel):
    status: str = Field(..., description="success | unknown | low_quality | no_face | spoof_rejected")
    user_id: str | None = None
    display_name: str | None = None
    similarity: float | None = None
    threshold: float | None = None
    model_version: str | None = None
    message: str = ""
    quality: dict | None = None
    count: int | None = None
    challenge: str | None = None
    timestamp: datetime | None = None


class QualityReportOut(BaseModel):
    face_detected: bool
    detection_confidence: float | None
    face_size_ratio: float | None
    blur_score: float | None
    brightness: float | None
    quality_passed: bool
    reasons: list[str]


class HealthOut(BaseModel):
    status: str
    env: str
    ml_stack_available: bool
    model_version: str
    index_backend: str
    database_url_scheme: str


class AdminLoginRequest(BaseModel):
    username: str
    password: str


class AdminTokenOut(BaseModel):
    access_token: str
    token_type: str = "bearer"


class AdminUserOut(BaseModel):
    id: str
    username: str
    role: str
    is_active: bool

    model_config = ConfigDict(from_attributes=True)
