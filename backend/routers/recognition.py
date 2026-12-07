from __future__ import annotations

import logging

import numpy as np
from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, status
from sqlalchemy.orm import Session

from core.config import settings

from .. import recognition_service as rs
from ..db import get_db
from ..models import FaceEmbeddingRecord, User
from ..schemas import RecognitionResult
from ..security import require_role
from .users import _slugify

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/v1/recognition", tags=["recognition"], dependencies=[Depends(require_role("MANAGER"))])

MIN_ENROLLMENT_IMAGES = 3


def _require_ml_stack() -> None:
    if not rs.ml_stack_available():
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=(
                "ML stack (torch/facenet-pytorch) is not installed in this environment. "
                "Install requirements-ml.txt to enable recognition endpoints."
            ),
        )


@router.post("/register", response_model=RecognitionResult, status_code=status.HTTP_201_CREATED, dependencies=[Depends(require_role("ADMIN"))])
async def register(
    display_name: str = Form(...),
    images: list[UploadFile] = File(...),
    db: Session = Depends(get_db),
) -> RecognitionResult:
    """
    Multi-shot enrollment (replaces the Gradio 7-step wizard for API
    clients). Each image is quality-gated; images that fail quality are
    skipped rather than silently degrading the enrolled embedding. Requires
    at least MIN_ENROLLMENT_IMAGES images to pass quality.
    """
    _require_ml_stack()

    slug = _slugify(display_name)
    if db.query(User).filter(User.slug == slug).first():
        raise HTTPException(status_code=409, detail=f"User '{display_name}' already registered.")

    embeddings = []
    for upload in images:
        raw = await upload.read()
        try:
            image = rs.load_image(raw)
        except Exception:
            continue
        embedding, _report = rs.assess_and_embed(image)
        if embedding is not None:
            embeddings.append(embedding)

    if len(embeddings) < MIN_ENROLLMENT_IMAGES:
        raise HTTPException(
            status_code=422,
            detail=(
                f"Only {len(embeddings)} of {len(images)} images passed quality gating; "
                f"need at least {MIN_ENROLLMENT_IMAGES}."
            ),
        )

    mean_emb = np.mean(np.stack(embeddings), axis=0)
    norm = np.linalg.norm(mean_emb)
    if norm > 0:
        mean_emb = mean_emb / norm

    user = User(display_name=display_name, slug=slug)
    db.add(user)
    db.flush()  # assign user.id

    db.add(
        FaceEmbeddingRecord(
            user_id=user.id,
            vector=rs.vector_to_bytes(mean_emb),
            dim=mean_emb.shape[0],
            model_version=rs.get_embedder().model_version,
            source_image_count=len(embeddings),
        )
    )
    db.commit()

    return RecognitionResult(
        status="success",
        user_id=user.id,
        display_name=user.display_name,
        model_version=rs.get_embedder().model_version,
        message=f"Registered with {len(embeddings)}/{len(images)} usable images.",
    )


@router.post("/verify", response_model=RecognitionResult)
async def verify(
    user_id: str = Form(...),
    image: UploadFile = File(...),
    db: Session = Depends(get_db),
) -> RecognitionResult:
    """1:1 verification: is this image the claimed `user_id`?"""
    _require_ml_stack()

    user = db.get(User, user_id)
    if not user:
        raise HTTPException(status_code=404, detail="User not found")

    raw = await image.read()
    pil_image = rs.load_image(raw)
    embedding, report = rs.assess_and_embed(pil_image)
    if embedding is None:
        return RecognitionResult(status="low_quality" if report.get("face_detected") else "no_face",
                                  message="Face did not pass quality gating.", threshold=settings.face_match_threshold)

    record = db.query(FaceEmbeddingRecord).filter(FaceEmbeddingRecord.user_id == user_id).first()
    if not record:
        raise HTTPException(status_code=404, detail="No enrolled embedding for this user")

    stored = rs.bytes_to_vector(record.vector)
    similarity = float(np.dot(embedding / np.linalg.norm(embedding), stored / np.linalg.norm(stored)))
    accepted = similarity >= settings.face_match_threshold

    return RecognitionResult(
        status="success" if accepted else "unknown",
        user_id=user_id if accepted else None,
        display_name=user.display_name if accepted else None,
        similarity=similarity,
        threshold=settings.face_match_threshold,
        model_version=record.model_version,
        message="Match" if accepted else f"Below threshold ({similarity:.3f} < {settings.face_match_threshold:.3f})",
    )


@router.post("/identify", response_model=RecognitionResult)
async def identify(image: UploadFile = File(...), db: Session = Depends(get_db)) -> RecognitionResult:
    """1:N identification: who (if anyone) is this?"""
    _require_ml_stack()

    raw = await image.read()
    pil_image = rs.load_image(raw)
    embedding, report = rs.assess_and_embed(pil_image)
    if embedding is None:
        return RecognitionResult(status="low_quality" if report.get("face_detected") else "no_face",
                                  message="Face did not pass quality gating.", threshold=settings.face_match_threshold)

    matches = rs.search(db, embedding, top_k=settings.top_k)
    if not matches or matches[0].similarity < settings.face_match_threshold:
        best = matches[0].similarity if matches else None
        return RecognitionResult(
            status="unknown",
            similarity=best,
            threshold=settings.face_match_threshold,
            message="No enrolled identity matched above threshold.",
        )

    best = matches[0]
    user = db.get(User, best.identity_id)
    return RecognitionResult(
        status="success",
        user_id=best.identity_id,
        display_name=user.display_name if user else None,
        similarity=best.similarity,
        threshold=settings.face_match_threshold,
        message="Match",
    )
