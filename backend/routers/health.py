from __future__ import annotations

from urllib.parse import urlparse

from fastapi import APIRouter

from core.config import settings

from ..schemas import HealthOut

router = APIRouter(prefix="/api/v1", tags=["health"])


def _ml_stack_available() -> bool:
    try:
        import facenet_pytorch  # noqa: F401
        import torch  # noqa: F401

        return True
    except ImportError:
        return False


@router.get("/health", response_model=HealthOut)
def health() -> HealthOut:
    return HealthOut(
        status="ok",
        env=settings.env,
        ml_stack_available=_ml_stack_available(),
        model_version=settings.model_version,
        index_backend=settings.index_backend,
        database_url_scheme=urlparse(settings.database_url).scheme or "sqlite",
    )
