"""SQLite-backed job queue with a single subprocess slot."""

from __future__ import annotations

import asyncio
import json
import logging
import subprocess
import sys
from contextlib import suppress
from pathlib import Path
from time import monotonic
from typing import Any
from uuid import uuid4

from sqlalchemy.orm import Session

from core.config import settings

from .clock import utc_now
from .db import SessionLocal
from .models import AuditLog, Job

logger = logging.getLogger(__name__)

ACTIVE = {"queued", "running", "cancelling"}
TERMINAL = {"succeeded", "cancelled", "failed", "interrupted"}


def job_dir(job_id: str) -> Path:
    return settings.data_dir / "jobs" / job_id


def enqueue(db: Session, kind: str, name: str, params: dict, actor: str, job_id: str | None = None) -> Job:
    job_id = job_id or str(uuid4())
    directory = job_dir(job_id)
    directory.mkdir(parents=True, exist_ok=True)
    job = Job(id=job_id, kind=kind, name=name, actor=actor, params=params, log_path=str(directory / "worker.log"))
    db.add(job)
    db.add(AuditLog(actor=actor, action=f"queue_{kind}", target=job_id,
                    detail={"override": True} if params.get("override") else None))
    db.commit()
    return job


def serialize(job: Job) -> dict:
    return {
        "id": job.id, "kind": job.kind, "name": job.name, "status": job.status,
        "progress": job.progress, "created_at": job.created_at, "started_at": job.started_at,
        "ended_at": job.ended_at, "error": job.error, "result": job.result,
        "resumable": job.kind == "train" and (job_dir(job.id) / "run" / "resume.pth").is_file(),
    }


def snapshot(job: Job) -> dict:
    directory = job_dir(job.id)
    events: list[Any] = []
    path = directory / "events.jsonl"
    if path.exists():
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                with suppress(json.JSONDecodeError):
                    events.append(json.loads(line))
    logs = ""
    path = Path(job.log_path)
    if path.exists():
        with path.open("rb") as handle:
            handle.seek(max(0, path.stat().st_size - 16000))
            logs = handle.read().decode(errors="replace")
    return {**serialize(job), "events": events[-600:], "logs": logs}


def mark_orphans() -> None:
    with SessionLocal.begin() as db:
        for row in db.query(Job).filter(Job.status.in_({"running", "cancelling"})):
            row.status = "interrupted"
            row.error = "The local server restarted while this job was running."
            row.ended_at = utc_now()
            directory = job_dir(row.id)
            for filename in (f"vectors-{row.attempt}.bin", f"result-{row.attempt}.json", "incoming.zip", "incoming-pairs.txt"):
                (directory / filename).unlink(missing_ok=True)


def _finalize(job_id: str, attempt: str, code: int) -> None:
    from .model_ops import finalize_result
    from .recognition_service import recognition_lock

    directory = job_dir(job_id)
    path = directory / f"result-{attempt}.json"
    try:
        with recognition_lock, SessionLocal.begin() as db:
            job = db.get(Job, job_id)
            if job is None or job.attempt != attempt or job.status not in {"running", "cancelling"}:
                return
            job.ended_at = utc_now()
            if job.status == "cancelling" or code == 3:
                job.status = "cancelled"
                return
            payload = json.loads(path.read_text()) if path.exists() else {}
            if code:
                job.status = "failed"
                job.error = payload.get("error") or f"Worker stopped with exit code {code}. See the log."
            else:
                job.result = finalize_result(db, job, payload)
                job.status = "succeeded"
                job.progress = 1
    except Exception as exc:
        with SessionLocal.begin() as db:
            job = db.get(Job, job_id)
            if job and job.attempt == attempt:
                job.status, job.error, job.ended_at = "failed", str(exc), utc_now()
    finally:
        path.unlink(missing_ok=True)
        (directory / f"vectors-{attempt}.bin").unlink(missing_ok=True)


async def supervise() -> None:
    from .retention import prune

    last_prune = float("-inf")
    process: asyncio.subprocess.Process | None = None
    current: tuple[str, str] | None = None
    try:
        while True:
            if process is not None and process.returncode is not None and current:
                await asyncio.to_thread(_finalize, *current, process.returncode)
                process, current = None, None
            if process is None:
                selected = None
                with SessionLocal.begin() as db:
                    row = db.query(Job).filter_by(status="queued").order_by(Job.created_at).first()
                    if row is not None:
                        row.status, row.started_at = "running", utc_now()
                        row.attempt = uuid4().hex
                        selected = (row.id, row.attempt, row.log_path)
                if selected:
                    job_id, attempt, log_path = selected
                    current = (job_id, attempt)
                    try:
                        with open(log_path, "ab", buffering=0) as log:
                            entry = ("--job-worker",) if getattr(sys, "frozen", False) else ("-m", "backend.worker")
                            process = await asyncio.create_subprocess_exec(
                                sys.executable, *entry, job_id, attempt,
                                stdout=log, stderr=subprocess.STDOUT,
                            )
                    except OSError:
                        await asyncio.to_thread(_finalize, *current, 1)
                        process, current = None, None
            if monotonic() - last_prune >= 3600:
                try:
                    await asyncio.to_thread(prune)
                except Exception:
                    logger.exception("Retention maintenance could not finish")
                last_prune = monotonic()
            await asyncio.sleep(0.2)
    finally:
        if process is not None and process.returncode is None:
            with suppress(ProcessLookupError):
                process.terminate()
            await process.wait()
        mark_orphans()
