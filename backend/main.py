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

from .db import init_db
from .routers import attendance, auth, health, recognition, users

logging.basicConfig(level=getattr(logging, settings.log_level.upper(), logging.INFO))
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    logger.info("VisiTrack API started (env=%s, database=%s)", settings.env, settings.database_url)
    yield


app = FastAPI(
    title="VisiTrack API",
    version="2.0.0",
    description="Face-recognition attendance platform — REST API (backend/).",
    lifespan=lifespan,
)

# CORS: permissive in development, expected to be locked down to the actual
# frontend origin(s) via env-driven config in a real deployment. Not doing
# that configurability here to avoid inventing a frontend origin that
# doesn't exist yet.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"] if settings.env == "development" else [],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(health.router)
app.include_router(auth.router)
app.include_router(users.router)
app.include_router(recognition.router)
app.include_router(attendance.router)


def main() -> None:  # pragma: no cover
    import uvicorn

    uvicorn.run("backend.main:app", host="0.0.0.0", port=8000, reload=False)


if __name__ == "__main__":  # pragma: no cover
    main()
