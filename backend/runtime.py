from datetime import time
from functools import lru_cache
from pathlib import Path
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from cryptography.fernet import Fernet
from pydantic import BaseModel, Field, field_validator, model_validator
from sqlalchemy.orm import Session

from core.config import settings

from .clock import local_zone
from .models import AppState, ModelVersion

MOCK_BASELINE = "visitrack-mock"
BASELINE = MOCK_BASELINE if settings.mock_ml else settings.model_version


class RuntimeSettings(BaseModel):
    timezone: str = Field(default_factory=lambda: local_zone().key)
    work_start: time = settings.work_start
    work_end: time = settings.work_end
    grace_minutes: int = Field(default=5, ge=0, le=180)
    threshold: float | None = Field(default=None, ge=-1, le=1)
    liveness: bool = settings.liveness_enabled
    vote_frames: int = Field(default=settings.temporal_vote_window, ge=1, le=30)
    frame_rate: int = Field(default=settings.recognition_frame_interval, ge=1, le=15)
    cooldown_seconds: int = Field(default=settings.attendance_cooldown_seconds, ge=0, le=3600)
    min_blur: float = Field(default=settings.quality_min_blur_score, ge=0)
    min_brightness: float = Field(default=settings.quality_min_brightness, ge=0, le=255)
    max_brightness: float = Field(default=settings.quality_max_brightness, ge=0, le=255)
    min_face_ratio: float = Field(default=settings.quality_min_face_size_ratio, ge=0, le=1)
    max_yaw: float = Field(default=settings.quality_max_abs_yaw, ge=0, le=90)
    score_strategy: str = Field(default="max", pattern="^(max|top_k|mean)$")
    score_top_k: int = Field(default=3, ge=1, le=20)
    retention_days: int = Field(default=0, ge=0, le=3650)

    @field_validator("timezone")
    @classmethod
    def validate_timezone(cls, name: str) -> str:
        try:
            return ZoneInfo(name).key
        except (ValueError, ZoneInfoNotFoundError) as exc:
            raise ValueError("Enter an IANA time zone such as Asia/Kolkata") from exc

    @model_validator(mode="after")
    def validate_ranges(self) -> "RuntimeSettings":
        if self.min_brightness > self.max_brightness:
            raise ValueError("Minimum brightness must be at or below maximum brightness")
        if self.work_start >= self.work_end:
            raise ValueError("Work end must be after work start on the same day")
        return self


def runtime(db: Session) -> RuntimeSettings:
    row = db.get(AppState, "settings")
    return RuntimeSettings.model_validate(row.value if row else {})


def model_is_mock(model: ModelVersion) -> bool:
    return model.name == MOCK_BASELINE or bool((model.metrics or {}).get("synthetic"))


def active_model(db: Session) -> ModelVersion:
    row = db.get(AppState, "model")
    name = row.value["name"] if row else BASELINE
    model = db.query(ModelVersion).filter_by(name=name).one_or_none()
    if model is None:
        raise RuntimeError(f"The active model {name} is missing from the registry.")
    if model_is_mock(model) != settings.mock_ml:
        raise RuntimeError("The active model is from a different recognition mode. Use a separate data directory.")
    return model


def match_threshold(model: ModelVersion, config: RuntimeSettings) -> float:
    if config.threshold is not None:
        return config.threshold
    calibration = (model.metrics or {}).get("calibration", {})
    applicable = (
        calibration.get("strategy", config.score_strategy) == config.score_strategy
        and (config.score_strategy != "top_k" or calibration.get("top_k", config.score_top_k) == config.score_top_k)
    )
    return model.threshold if model.threshold is not None and applicable else settings.face_match_threshold


@lru_cache(maxsize=1)
def encryption() -> Fernet | None:
    key = settings.encryption_key
    if settings.encryption_key_file:
        if key:
            raise RuntimeError("Configure either the biometric key or the biometric keyfile")
        key = Path(settings.encryption_key_file).read_text().strip()
    return Fernet(key.encode("ascii")) if key else None


def seal(payload: bytes) -> bytes:
    cipher = encryption()
    return b"VT1\0" + cipher.encrypt(payload) if cipher else payload


def unseal(payload: bytes) -> bytes:
    if not payload.startswith(b"VT1\0"):
        return payload
    cipher = encryption()
    if cipher is None:
        raise RuntimeError("Set the biometric encryption key to read the encrypted data.")
    return cipher.decrypt(payload[4:])
