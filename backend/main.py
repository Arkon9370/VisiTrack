"""
backend/main.py
----------------
FastAPI application entry point. Run with:

    uvicorn backend.main:app --reload --port 8000

or via `python -m backend.main` for a plain run. Interactive API docs are
served at /docs (Swagger UI) and /redoc.
"""

from __future__ import annotations

import asyncio
import logging
from contextlib import asynccontextmanager, suppress
from urllib.parse import urlsplit

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from filelock import FileLock

from core.config import settings
from visitrack.resources import resource_path

from .db import SessionLocal, init_db
from .models import ModelVersion
from .queue import mark_orphans, supervise
from .routers import admin, attendance, auth, datasets, health, jobs, kiosk, models, recognition, users
from .routers import settings as settings_router
from .runtime import BASELINE, active_model, encryption, runtime
from .security import signing_secret

logging.basicConfig(level=getattr(logging, settings.log_level.upper(), logging.INFO))
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    with FileLock(settings.data_dir / ".server.lock", timeout=0):
        signing_secret()
        if settings.mock_ml and settings.env == "production":
            raise RuntimeError("Mock recognition is available in development only")
        encryption()
        init_db()
        with SessionLocal.begin() as db:
            runtime(db)
            if db.query(ModelVersion).filter_by(name=BASELINE).first() is None:
                db.add(ModelVersion(name=BASELINE, checkpoint_path=settings.model_path if settings.model_path and not settings.mock_ml else None))
                db.flush()
            active_model(db)
        logger.info("VisiTrack API started (env=%s)", settings.env)
        mark_orphans()
        queue_task = asyncio.create_task(supervise())
        try:
            yield
        finally:
            queue_task.cancel()
            with suppress(asyncio.CancelledError):
                await queue_task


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


@app.middleware("http")
async def check_host(request: Request, call_next):
    try:
        host = urlsplit("//" + request.headers.get("host", "")).hostname
    except ValueError:
        host = None
    if host not in settings.allowed_hosts:
        return JSONResponse({"detail": "Use a configured VisiTrack hostname."}, status_code=400)
    return await call_next(request)

app.include_router(health.router)
app.include_router(admin.router)
app.include_router(auth.router)
app.include_router(users.router)
app.include_router(recognition.router)
app.include_router(attendance.router)
app.include_router(kiosk.router)
app.include_router(settings_router.router)
app.include_router(datasets.router)
app.include_router(jobs.router)
app.include_router(models.router)


frontend = resource_path("frontend", "dist")
if (frontend / "assets").is_dir():
    app.mount("/assets", StaticFiles(directory=frontend / "assets"), name="web-assets")


@app.get("/{path:path}", include_in_schema=False)
def spa(path: str):
    if path.startswith(("api/", "assets/")):
        raise HTTPException(404, "Route not found")
    if (frontend / "index.html").is_file():
        return FileResponse(frontend / "index.html", headers={"Cache-Control": "no-cache"})
    return HTMLResponse(
        "<h1>VisiTrack web app is not built</h1><p>Run visitrack serve to build and open the app.</p>",
        status_code=503,
    )


def main() -> None:  # pragma: no cover
    import uvicorn

    uvicorn.run("backend.main:app", host="127.0.0.1", port=8000, reload=False)


if __name__ == "__main__":  # pragma: no cover
    main()
