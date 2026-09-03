"""
backend/recognition_service.py
-------------------------------
Bridges the UI-agnostic `core/` pipeline (detector, embedder, quality,
matcher) to the SQL-backed `backend/` models. Kept as a separate module
(rather than inline in the routers) so it's independently unit-testable and
so the ML dependency boundary is explicit: importing this module is safe
without torch installed; *calling* `get_embedder()` is what requires it,
and raises a clear `RuntimeError` with install instructions if missing
rather than an opaque ImportError deep in a request handler.
"""

from __future__ import annotations

import io

import numpy as np
from sqlalchemy.orm import Session

from core.matcher import BruteForceIndex, Match
from core.quality import FaceQualityChecker

_embedder = None
_detector = None
_quality_checker: FaceQualityChecker | None = None


def ml_stack_available() -> bool:
    try:
        import facenet_pytorch  # noqa: F401
        import torch  # noqa: F401

        return True
    except ImportError:
        return False


def get_detector():
    global _detector
    if _detector is None:
        from core.detector import FaceDetector

        _detector = FaceDetector()
    return _detector


def get_embedder():
    global _embedder
    if _embedder is None:
        from core.embedder import FaceEmbedder

        _embedder = FaceEmbedder(detector=get_detector())
    return _embedder


def get_quality_checker() -> FaceQualityChecker:
    global _quality_checker
    if _quality_checker is None:
        _quality_checker = FaceQualityChecker()
    return _quality_checker


def vector_to_bytes(vec: np.ndarray) -> bytes:
    return np.asarray(vec, dtype=np.float32).tobytes()


def bytes_to_vector(b: bytes) -> np.ndarray:
    return np.frombuffer(b, dtype=np.float32)


def load_image(raw_bytes: bytes):
    from PIL import Image

    return Image.open(io.BytesIO(raw_bytes)).convert("RGB")


def assess_and_embed(image) -> tuple[np.ndarray | None, dict]:
    """
    Run detection -> quality gate -> embedding for a single image.
    Returns (embedding_or_None, quality_report_dict).
    """
    detector = get_detector()
    embedder = get_embedder()
    checker = get_quality_checker()

    face_tensor, boxes, probs = detector.detect_with_box(image)
    box = boxes[0].tolist() if boxes is not None and len(boxes) else None
    prob = float(probs[0]) if probs is not None and len(probs) else None

    report = checker.assess(image, box=box, detection_confidence=prob)
    if not report.quality_passed or face_tensor is None:
        return None, report.to_dict()

    embedding = embedder.embed_tensor(face_tensor)
    return embedding.numpy(), report.to_dict()


def build_index_from_db(db: Session) -> BruteForceIndex:
    """Rebuild the in-memory search index from the `face_embeddings` table.
    Fine for the gallery sizes this targets; a high-QPS deployment would
    instead maintain the index incrementally (add()/remove() on write) —
    see ROADMAP.md."""
    from .models import FaceEmbeddingRecord

    index = BruteForceIndex(dim=512)
    for rec in db.query(FaceEmbeddingRecord).all():
        index.add(rec.user_id, bytes_to_vector(rec.vector))
    return index


def search(db: Session, query_embedding: np.ndarray, top_k: int = 5) -> list[Match]:
    index = build_index_from_db(db)
    return index.search(query_embedding, top_k=top_k)
