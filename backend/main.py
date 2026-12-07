"""
backend/main.py
----------------
FastAPI application entry point. Run with:

    uvicorn backend.main:app --reload --port 8000

or via `python -m backend.main` for a plain run. Interactive API docs are
served at /docs (Swagger UI) and /redoc.
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from core.config import settings

from .db import SessionLocal, init_db
from .models import ModelVersion
from .routers import admin, attendance, auth, health, kiosk, recognition, users
from .routers import settings as settings_router
from .runtime import BASELINE, encryption
from .security import signing_secret

logging.basicConfig(level=getattr(logging, settings.log_level.upper(), logging.INFO))
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    signing_secret()
    if settings.mock_ml and settings.env == "production":
        raise RuntimeError("Mock recognition is available in development only")
    encryption()
    init_db()
    with SessionLocal.begin() as db:
        if db.query(ModelVersion).filter_by(name=BASELINE).first() is None:
            db.add(ModelVersion(name=BASELINE, checkpoint_path=settings.model_path or None))
    logger.info("VisiTrack API started (env=%s)", settings.env)
    yield


app = FastAPI(
    title="VisiTrack API",
    version="2.0.0",
    description="Face-recognition attendance platform — REST API (backend/).",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=list(settings.cors_origins),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(health.router)
app.include_router(admin.router)
app.include_router(auth.router)
app.include_router(users.router)
app.include_router(recognition.router)
app.include_router(attendance.router)
app.include_router(kiosk.router)
app.include_router(settings_router.router)


def main() -> None:  # pragma: no cover
    import uvicorn

    uvicorn.run("backend.main:app", host="127.0.0.1", port=8000, reload=False)


if __name__ == "__main__":  # pragma: no cover
    main()
