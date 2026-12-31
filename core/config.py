"""
core/config.py
---------------
Centralized, environment-driven configuration for VisiTrack.

Every tunable parameter that was previously hard-coded (thresholds, paths,
device selection, etc.) is defined here and can be overridden via
environment variables. This module has zero heavy dependencies (no torch,
no facenet) so it can be imported cheaply by any layer (CLI, API, tests).
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from datetime import time
from pathlib import Path

from visitrack.resources import default_data_dir, resource_path

PACKAGE_ROOT = resource_path()


def _env_str(name: str, default: str) -> str:
    return os.environ.get(name, default)


def _env_float(name: str, default: float) -> float:
    val = os.environ.get(name)
    return float(val) if val is not None else default


def _env_int(name: str, default: int) -> int:
    val = os.environ.get(name)
    return int(val) if val is not None else default


def _env_bool(name: str, default: bool) -> bool:
    val = os.environ.get(name)
    if val is None:
        return default
    return val.strip().lower() in {"1", "true", "yes", "on"}


def _data_dir() -> Path:
    return Path(_env_str("VISITRACK_DATA_DIR", str(default_data_dir()))).expanduser().resolve()


@dataclass(frozen=True)
class Settings:
    """
    Immutable application settings, resolved once at import time from the
    process environment. Nothing here is a claim about calibration — see
    ARCHITECTURE.md / evaluation/ for how FACE_MATCH_THRESHOLD should
    actually be chosen for a given deployment and model.
    """

    env: str = field(default_factory=lambda: _env_str("VISITRACK_ENV", "development"))
    log_level: str = field(default_factory=lambda: _env_str("LOG_LEVEL", "INFO"))

    # -- Storage -----------------------------------------------------------
    data_dir: Path = field(default_factory=_data_dir)
    database_url: str = field(
        default_factory=lambda: _env_str(
            "DATABASE_URL", "sqlite:///" + str(_data_dir() / "visitrack.db")
        )
    )

    # -- Model / device ------------------------------------------------------
    models_dir: Path = field(default_factory=lambda: Path(
        _env_str("VISITRACK_MODELS_DIR", str(_data_dir() / "models")),
    ).expanduser().resolve())
    model_path: str = field(default_factory=lambda: _env_str("MODEL_PATH", ""))
    model_version: str = field(default_factory=lambda: _env_str("MODEL_VERSION", "facenet-vggface2-baseline"))
    device: str = field(default_factory=lambda: _env_str("DEVICE", "auto"))  # auto | cpu | cuda

    cpu_threads: int = field(default_factory=lambda: max(1, _env_int("VISITRACK_CPU_THREADS", min(4, os.cpu_count() or 1))))

    # -- Detection / embedding -----------------------------------------------
    face_image_size: int = field(default_factory=lambda: _env_int("FACE_IMAGE_SIZE", 160))
    min_face_size: int = field(default_factory=lambda: _env_int("MIN_FACE_SIZE", 40))
    detector_confidence_threshold: float = field(
        default_factory=lambda: _env_float("DETECTOR_CONFIDENCE_THRESHOLD", 0.90)
    )

    # -- Matching -------------------------------------------------------------
    # On LFW, 0.72 recognises 95.3% of enrolled people and accepts 0.9% of
    # strangers (docs/TRAINING.md). Calibrate on your own participants before
    # relying on it: webcam photos and other populations will score differently.
    face_match_threshold: float = field(default_factory=lambda: _env_float("FACE_MATCH_THRESHOLD", 0.72))
    top_k: int = field(default_factory=lambda: _env_int("TOP_K", 5))
    index_backend: str = field(default_factory=lambda: _env_str("INDEX_BACKEND", "BRUTE_FORCE"))  # BRUTE_FORCE | FAISS

    # -- Enrollment checks ----------------------------------------------------
    # Lowest similarity a photo may have to the rest of its own enrollment set.
    enrollment_min_similarity: float = field(default_factory=lambda: _env_float("ENROLLMENT_MIN_SIMILARITY", 0.5))

    # -- Quality gating (defaults are heuristic starting points, not
    # calibrated against a labeled quality dataset — tune per deployment) ---
    quality_min_blur_score: float = field(default_factory=lambda: _env_float("QUALITY_MIN_BLUR_SCORE", 60.0))
    quality_min_brightness: float = field(default_factory=lambda: _env_float("QUALITY_MIN_BRIGHTNESS", 40.0))
    quality_max_brightness: float = field(default_factory=lambda: _env_float("QUALITY_MAX_BRIGHTNESS", 235.0))
    # 0.05 of a 640x480 frame is a face of about 110x140 pixels, roughly where a seated person is.
    quality_min_face_size_ratio: float = field(default_factory=lambda: _env_float("QUALITY_MIN_FACE_SIZE_RATIO", 0.05))
    quality_max_abs_yaw: float = field(default_factory=lambda: _env_float("QUALITY_MAX_ABS_YAW", 35.0))

    # -- Liveness ---------------------------------------------------------
    liveness_enabled: bool = field(default_factory=lambda: _env_bool("LIVENESS_ENABLED", True))
    liveness_min_confidence: float = field(default_factory=lambda: _env_float("LIVENESS_MIN_CONFIDENCE", 0.6))

    # -- Real-time recognition / attendance debouncing ----------------------
    recognition_frame_interval: int = field(default_factory=lambda: _env_int("RECOGNITION_FRAME_INTERVAL", 5))
    temporal_vote_window: int = field(default_factory=lambda: _env_int("TEMPORAL_VOTE_WINDOW", 5))
    attendance_cooldown_seconds: int = field(default_factory=lambda: _env_int("ATTENDANCE_COOLDOWN_SECONDS", 60))

    work_start: time = field(default_factory=lambda: time.fromisoformat(_env_str("WORK_START", "09:00")))
    work_end: time = field(default_factory=lambda: time.fromisoformat(_env_str("WORK_END", "17:00")))
    encryption_key: str = field(default_factory=lambda: _env_str("VISITRACK_ENCRYPTION_KEY", ""), repr=False)
    encryption_key_file: str = field(default_factory=lambda: _env_str("VISITRACK_ENCRYPTION_KEY_FILE", ""))
    timezone: str = field(default_factory=lambda: _env_str("VISITRACK_TIMEZONE", ""))
    cors_origins: tuple[str, ...] = field(default_factory=lambda: tuple(
        origin.strip() for origin in _env_str("CORS_ORIGINS", "").split(",") if origin.strip()
    ))
    allowed_hosts: tuple[str, ...] = field(default_factory=lambda: tuple(
        host.strip().lower() for host in _env_str(
            "VISITRACK_ALLOWED_HOSTS", "localhost,127.0.0.1,::1,testserver",
        ).split(",") if host.strip()
    ))
    mock_ml: bool = field(default_factory=lambda: _env_bool("VISITRACK_MOCK_ML", False))

    # -- Auth ---------------------------------------------------------------
    jwt_secret: str = field(default_factory=lambda: _env_str("JWT_SECRET", ""), repr=False)
    jwt_algorithm: str = field(default_factory=lambda: _env_str("JWT_ALGORITHM", "HS256"))
    jwt_expire_minutes: int = field(default_factory=lambda: _env_int("JWT_EXPIRE_MINUTES", 60 * 8))


settings = Settings()
