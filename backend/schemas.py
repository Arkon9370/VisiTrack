from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field


class UserOut(BaseModel):
    id: str
    display_name: str
    slug: str
    created_at: datetime
    is_active: bool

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
