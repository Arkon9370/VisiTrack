import asyncio
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.encoders import jsonable_encoder
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from sqlalchemy.orm import Session

from training.data import dataset_root, metadata
from training.train import RunConfig

from ..clock import utc_now
from ..db import SessionLocal, get_db
from ..models import AdminUser, AuditLog, Job
from ..queue import TERMINAL, enqueue, job_dir, serialize, snapshot
from ..recognition_service import recognition_lock
from ..security import decode_access_token, oauth2_scheme, require_role

router = APIRouter(prefix="/api/v1/jobs", tags=["jobs"], dependencies=[Depends(require_role("MANAGER"))])
admin_role = Depends(require_role("ADMIN"))


class TrainingRequest(BaseModel):
    dataset: str | None = None
    config: dict
    name: str = "Fine-tuning run"


@router.post("/train", status_code=202)
def train(payload: TrainingRequest, db: Session = Depends(get_db), admin: AdminUser = admin_role) -> dict:
    from core.config import settings

    try:
        path = dataset_root(payload.dataset) if payload.dataset else None
        config = RunConfig.model_validate({**payload.config, "dataset": path, "output": Path("unused"), "resume": False})
        if config.smoke and not settings.mock_ml:
            raise ValueError("Synthetic jobs require a development server with mock recognition.")
        if path:
            meta = metadata(path)
            if not meta.get("preprocessed") or meta["purpose"] != "training":
                raise ValueError("Preprocess a training dataset before creating the run.")
    except (ValueError, OSError) as exc:
        raise HTTPException(422, str(exc)) from exc
    return serialize(enqueue(db, "train", payload.name[:120], {
        "config": config.model_dump(mode="json", exclude={"dataset", "output", "resume"}),
        "dataset": payload.dataset,
    }, admin.username))


@router.post("/weights", status_code=202)
def weights(db: Session = Depends(get_db), admin: AdminUser = admin_role) -> dict:
    job = db.query(Job).filter(Job.kind == "weights", Job.status.in_({"queued", "running"})).first()
    return serialize(job or enqueue(db, "weights", "Prepare baseline model", {}, admin.username))


@router.get("")
def list_jobs(db: Session = Depends(get_db)) -> list[dict]:
    return [serialize(row) for row in db.query(Job).order_by(Job.created_at.desc()).limit(150)]


def get_job(db: Session, job_id: str) -> Job:
    job = db.get(Job, job_id)
    if job is None:
        raise HTTPException(404, "Job not found")
    return job


@router.get("/{job_id}")
def read_job(job_id: str, db: Session = Depends(get_db)) -> dict:
    return snapshot(get_job(db, job_id))


@router.post("/{job_id}/stop")
def stop(job_id: str, db: Session = Depends(get_db), admin: AdminUser = admin_role) -> dict:
    with recognition_lock:
        job = get_job(db, job_id)
        if job.status == "queued":
            job.status, job.ended_at = "cancelled", utc_now()
            for filename in ("incoming.zip", "incoming-pairs.txt"):
                (job_dir(job.id) / filename).unlink(missing_ok=True)
        elif job.status == "running":
            job.status = "cancelling"
        db.add(AuditLog(actor=admin.username, action="stop_job", target=job_id))
        db.commit()
        return serialize(job)


@router.post("/{job_id}/resume", status_code=202)
def resume(job_id: str, db: Session = Depends(get_db), admin: AdminUser = admin_role) -> dict:
    with recognition_lock:
        job = get_job(db, job_id)
        if job.kind != "train" or job.status not in {"interrupted", "cancelled", "failed"}:
            raise HTTPException(409, "Only stopped or interrupted training jobs can be resumed")
        job.params = {**job.params, "resume": (job_dir(job.id) / "run" / "resume.pth").exists()}
        job.status, job.error, job.attempt = "queued", None, None
        job.ended_at = None
        db.add(AuditLog(actor=admin.username, action="resume_job", target=job_id))
        db.commit()
        return serialize(job)


@router.get("/{job_id}/events")
async def stream(job_id: str, request: Request, token: str | None = Depends(oauth2_scheme)) -> StreamingResponse:
    import json

    with SessionLocal() as db:
        get_job(db, job_id)

    async def generate():
        previous = ""
        while not await request.is_disconnected():
            if not token or decode_access_token(token) is None:
                return
            with SessionLocal() as db:
                job = get_job(db, job_id)
                content = json.dumps(jsonable_encoder(snapshot(job)), ensure_ascii=False)
                complete = job.status in TERMINAL
            if previous != content:
                yield f"data: {content}\n\n"
                previous = content
            else:
                yield ": heartbeat\n\n"
            if complete:
                return
            await asyncio.sleep(0.7)

    return StreamingResponse(generate(), media_type="text/event-stream", headers={"Cache-Control": "no-store"})
