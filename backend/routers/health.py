from __future__ import annotations

from urllib.parse import urlparse

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from core.config import settings

from ..db import get_db
from ..recognition_service import ml_stack_available
from ..runtime import active_model
from ..schemas import HealthOut

router = APIRouter(prefix="/api/v1", tags=["health"])


@router.get("/health", response_model=HealthOut)
def health(db: Session = Depends(get_db)) -> HealthOut:
    return HealthOut(
        status="ok",
        env=settings.env,
        ml_stack_available=ml_stack_available(),
        model_version=active_model(db).name,
        index_backend=settings.index_backend,
        database_url_scheme=urlparse(settings.database_url).scheme or "sqlite",
    )
