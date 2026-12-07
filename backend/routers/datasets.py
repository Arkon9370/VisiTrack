from __future__ import annotations

import shutil
from pathlib import Path
from typing import Literal
from uuid import uuid4

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from fastapi.responses import Response
from sqlalchemy.orm import Session

from training.data import dataset_root, image_bytes, import_items, metadata, summary

from .. import recognition_service as rs
from ..clock import utc_now
from ..db import get_db
from ..models import AdminUser, AuditLog, Job
from ..queue import ACTIVE, enqueue, job_dir, serialize
from ..runtime import active_model, runtime, unseal
from ..security import require_role

router = APIRouter(prefix="/api/v1/datasets", tags=["datasets"], dependencies=[Depends(require_role("MANAGER"))])
admin_role = Depends(require_role("ADMIN"))
MAX_UPLOAD = 1024**3


def existing(dataset_id: str) -> Path:
    try:
        root = dataset_root(dataset_id)
        if (root / "meta.json").is_file():
            return root
    except ValueError:
        pass
    raise HTTPException(404, "Dataset not found")


def ensure_no_jobs(db: Session, dataset_id: str | None = None) -> None:
    for job in db.query(Job).filter(Job.status.in_(ACTIVE)):
        if dataset_id is None and job.kind in {"train", "import", "preprocess", "evaluate", "promote"}:
            raise HTTPException(409, "Stop or finish active dataset and model jobs before deleting biometric data.")
        if dataset_id is not None and job.params.get("dataset") == dataset_id:
            raise HTTPException(409, "Stop or finish active jobs for this dataset first.")


def read_upload(upload: UploadFile, path: Path, limit: int) -> None:
    length = 0
    with path.open("wb") as target:
        while chunk := upload.file.read(1024 * 1024):
            length += len(chunk)
            if length > limit:
                raise HTTPException(413, "The file exceeds the local import limit")
            target.write(chunk)


@router.get("")
def list_datasets() -> list[dict]:
    return [
        summary(path.parent)
        for path in sorted(dataset_root("0" * 32).parent.glob("*/meta.json"))
        if len(path.parent.name) == 32
    ]


@router.get("/{dataset_id}")
def describe(dataset_id: str) -> dict:
    return summary(existing(dataset_id))


@router.post("/import", status_code=202)
def schedule_import(
    name: str = Form(..., min_length=1, max_length=120),
    source: Literal["folder", "zip", "enrolled", "kaggle"] = Form(...),
    notes: str = Form("", max_length=4000),
    purpose: Literal["training", "lfw"] = Form("training"),
    folder: str = Form(""),
    slug: str = Form(""),
    archive: UploadFile | None = File(None),
    pairs: UploadFile | None = File(None),
    authorized: bool = Form(False),
    db: Session = Depends(get_db),
    admin: AdminUser = admin_role,
) -> dict:
    if source != "enrolled" and (not authorized or not notes.strip()):
        raise HTTPException(422, "Confirm that you can use the images and record the source and terms.")
    if source == "zip" and archive is None:
        raise HTTPException(422, "Choose a ZIP file with one folder per identity.")
    if source == "folder" and not folder.strip():
        raise HTTPException(422, "Enter a local dataset folder.")
    if purpose == "lfw" and (source not in {"folder", "zip"} or pairs is None):
        raise HTTPException(422, "LFW requires locally obtained images and official pairs.txt.")
    dataset_id, job_id = uuid4().hex, str(uuid4())
    directory = job_dir(job_id)
    directory.mkdir(parents=True)
    try:
        if archive and source == "zip":
            read_upload(archive, directory / "incoming.zip", MAX_UPLOAD)
        if pairs and purpose == "lfw":
            read_upload(pairs, directory / "incoming-pairs.txt", 1024**2)
        job = enqueue(db, "import", name, {
            "dataset": dataset_id, "source": source, "notes": notes, "purpose": purpose,
            "folder": str(Path(folder).expanduser().resolve()) if source == "folder" else None,
            "slug": slug,
        }, admin.username, job_id)
    except Exception:
        shutil.rmtree(directory, ignore_errors=True)
        raise
    return serialize(job)


@router.post("/capture", status_code=201)
def capture(
    name: str = Form(..., min_length=1, max_length=120),
    identity: str = Form(..., min_length=1, max_length=120),
    consent: bool = Form(False),
    notes: str = Form("", max_length=4000),
    images: list[UploadFile] = File(...),
    dataset: str | None = Form(None),
    db: Session = Depends(get_db),
    admin: AdminUser = admin_role,
) -> dict:
    if not consent or not 2 <= len(images) <= 30:
        raise HTTPException(422, "Record consent for this dataset and capture 2 to 30 images.")
    with rs.recognition_lock:
        model, config = active_model(db), runtime(db)
        taken = utc_now().isoformat()
        items = []
        for i, image in enumerate(images):
            raw = image.file.read(rs.MAX_FRAME + 1)
            vector, _, _ = rs.assess_and_embed(rs.load_image(raw), model, config)
            if vector is not None:
                items.append((identity.strip(), f"capture-{i + 1}.jpg", raw, {"consent_at": taken}))
        if len(items) < 2:
            raise HTTPException(422, "At least two frames must pass the quality gate.")
        if dataset:
            from training.data import append_captures

            root = existing(dataset)
            ensure_no_jobs(db, dataset)
            try:
                append_captures(root, items)
            except ValueError as exc:
                raise HTTPException(422, str(exc)) from exc
        else:
            root = dataset_root(uuid4().hex)
            import_items(root, name, "webcam", notes, items)
        db.add(AuditLog(actor=admin.username, action="capture_dataset", target=root.name, detail={"count": len(items)}))
        db.commit()
        return summary(root)


@router.post("/{dataset_id}/preprocess", status_code=202)
def schedule_preprocess(dataset_id: str, db: Session = Depends(get_db), admin: AdminUser = admin_role) -> dict:
    with rs.recognition_lock:
        path = existing(dataset_id)
        ensure_no_jobs(db, dataset_id)
        return serialize(enqueue(db, "preprocess", f"Preprocess {metadata(path)['name']}",
                                 {"dataset": dataset_id}, admin.username))


@router.get("/{dataset_id}/samples/{image_id}")
def sample(dataset_id: str, image_id: int) -> Response:
    import io

    root = existing(dataset_id)
    row = next((item for item in metadata(root)["samples"] if item["id"] == image_id), None)
    if row is None:
        raise HTTPException(404, "This sample is unavailable")
    target = root / (row.get("aligned") or row["raw"])
    picture = image_bytes(unseal(target.read_bytes()))
    picture.thumbnail((280, 280))
    stream = io.BytesIO()
    picture.save(stream, format="JPEG", quality=82)
    return Response(stream.getvalue(), media_type="image/jpeg", headers={"Cache-Control": "no-store"})


@router.delete("/{dataset_id}", status_code=204)
def remove(dataset_id: str, db: Session = Depends(get_db), admin: AdminUser = admin_role) -> None:
    with rs.recognition_lock:
        path = existing(dataset_id)
        ensure_no_jobs(db, dataset_id)
        shutil.rmtree(path)
        db.add(AuditLog(actor=admin.username, action="delete_dataset", target=dataset_id))
        db.commit()
