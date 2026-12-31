"""Quality assessment and a process-local, versioned face gallery."""

from __future__ import annotations

import io
from collections import Counter
from functools import lru_cache
from pathlib import Path
from threading import RLock

import numpy as np
from fastapi import HTTPException
from PIL import Image, ImageOps, UnidentifiedImageError
from sqlalchemy.orm import Session

from core.config import settings
from core.detector import Detection
from core.matcher import EmbeddingIndex, Match, build_index
from core.quality import FaceQualityChecker

from .models import FaceEmbeddingRecord, ModelVersion, User
from .runtime import RuntimeSettings, active_model, seal, unseal

recognition_lock = RLock()
MAX_FRAME = 4 * 1024 * 1024
_index: EmbeddingIndex | None = None
_index_key: tuple[str, int] | None = None
_owners: dict[str, str] = {}
_prototypes: dict[str, np.ndarray] = {}


@lru_cache(maxsize=1)
def ml_stack_available() -> bool:
    if settings.mock_ml:
        return True
    try:
        import facenet_pytorch  # noqa: F401

        return True
    except (ImportError, OSError, RuntimeError):
        return False


@lru_cache(maxsize=1)
def get_detector():
    from core.detector import FaceDetector

    return FaceDetector()


@lru_cache(maxsize=2)
def _embedder(version: str, checkpoint: str | None):
    from core.embedder import FaceEmbedder

    try:
        return FaceEmbedder(weights_path=Path(checkpoint) if checkpoint else None, detector=get_detector())
    except (ImportError, OSError, RuntimeError) as exc:
        raise HTTPException(503, "Model unavailable. Check the ML installation and model weights in System.") from exc


def vector_to_bytes(vec: np.ndarray) -> bytes:
    return seal(np.asarray(vec, dtype="<f4").tobytes())


def bytes_to_vector(payload: bytes) -> np.ndarray:
    return np.frombuffer(unseal(payload), dtype="<f4")


def load_image(raw: bytes) -> Image.Image:
    if len(raw) > MAX_FRAME:
        raise HTTPException(413, "Use a JPEG or PNG smaller than 4 MiB")
    try:
        with Image.open(io.BytesIO(raw)) as image:
            if image.width * image.height > 16_000_000:
                raise HTTPException(413, "Use an image below 16 megapixels")
            return ImageOps.exif_transpose(image).convert("RGB")
    except (OSError, ValueError, UnidentifiedImageError, Image.DecompressionBombError) as exc:
        raise HTTPException(422, "Upload a readable JPEG or PNG") from exc


def crop_bytes(crop) -> bytes:
    if not isinstance(crop, Image.Image):
        values = crop.detach().cpu().numpy().transpose(1, 2, 0)
        crop = Image.fromarray(np.clip(np.rint(values * 128 + 127.5), 0, 255).astype(np.uint8))
    stream = io.BytesIO()
    crop.save(stream, format="PNG")
    return stream.getvalue()


@lru_cache(maxsize=2)
def _smoke_model(checkpoint: str):
    import torch

    from training.network import SmokeBackbone

    network = SmokeBackbone()
    network.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    return network.eval()


def embed_crop(crop, model: ModelVersion) -> np.ndarray:
    if settings.mock_ml and model.checkpoint_path:
        import torch

        values = (np.asarray(crop, dtype=np.float32).transpose(2, 0, 1) - 127.5) / 128
        with torch.inference_mode():
            vec = _smoke_model(model.checkpoint_path)(torch.from_numpy(values).unsqueeze(0))[0].numpy()
    elif settings.mock_ml:
        thumbnail = np.asarray(crop.resize((8, 8)), dtype=np.float32).reshape(-1) / 255
        vec = np.zeros(model.embedding_dim, dtype=np.float32)
        vec[:192] = thumbnail
        vec[192] = 1
    else:
        embedder = _embedder(model.name, model.checkpoint_path)
        if isinstance(crop, Image.Image):
            values = (np.asarray(crop, dtype=np.float32).transpose(2, 0, 1) - 127.5) / 128
            crop = embedder._torch.from_numpy(values)
        vec = np.asarray(embedder.embed_tensor(crop), dtype=np.float32)
    return vec / np.linalg.norm(vec)


def assess_and_embed(
    image: Image.Image, model: ModelVersion, config: RuntimeSettings,
) -> tuple[np.ndarray | None, dict, bytes | None]:
    if not ml_stack_available():
        raise HTTPException(503, "Install the ML requirements and prepare the model from System.")
    if settings.mock_ml:
        width, height = image.size
        crop = image.resize((160, 160))
        face = Detection(crop, [0, 0, width, height], 1.0)
    else:
        try:
            face = get_detector().observe(image)
        except (ImportError, OSError, RuntimeError) as exc:
            raise HTTPException(503, "Face detector unavailable. Check the ML installation in System.") from exc
    checker = FaceQualityChecker(
        min_blur_score=config.min_blur, min_brightness=config.min_brightness,
        max_brightness=config.max_brightness, min_face_size_ratio=config.min_face_ratio,
        max_abs_yaw=config.max_yaw,
    )
    report = checker.assess(
        image, box=face.box, detection_confidence=face.probability, landmarks=face.landmarks,
        visible_ratio=face.visible_ratio, crowded=face.crowded,
    )
    result = {**report.to_dict(), "box": face.box, "frame_size": list(image.size)}
    if face.crop is None or not report.quality_passed:
        return None, result, None
    return embed_crop(face.crop, model), result, crop_bytes(face.crop)


def invalidate_gallery() -> None:
    global _index, _index_key
    with recognition_lock:
        _index, _index_key = None, None
        _owners.clear()
        _prototypes.clear()


def refresh_user(db: Session, user_id: str, model_name: str) -> None:
    with recognition_lock:
        if _index is None or _index_key is None or _index_key[0] != model_name:
            return
        for key in [key for key, owner in _owners.items() if owner == user_id]:
            _index.remove(key)
            _owners.pop(key)
            _prototypes.pop(key)
        person = db.get(User, user_id)
        if person and person.is_active and not person.needs_reenrollment:
            for record in person.embeddings:
                if record.model_version == model_name:
                    vector = bytes_to_vector(record.vector)
                    _index.add(record.id, vector)
                    _owners[record.id] = person.id
                    _prototypes[record.id] = vector


def unlike_the_rest(vectors: list[np.ndarray], minimum: float) -> list[int]:
    """Return the positions of photos whose typical similarity to the other photos is too low."""
    scores = np.stack(vectors) @ np.stack(vectors).T
    return [i for i in range(len(vectors)) if np.median(np.delete(scores[i], i)) < minimum]


def already_enrolled(
    db: Session, vectors: list[np.ndarray], threshold: float, config: RuntimeSettings, user_id: str | None,
) -> User | None:
    """Return another active person whom at least half of these photos match."""
    counts: Counter[str] = Counter()
    for vector in vectors:
        counts.update(hit.identity_id for hit in search(db, vector, config, top_k=10_000)
                      if hit.identity_id != user_id and hit.similarity >= threshold)
    if not counts:
        return None
    owner, matches = counts.most_common(1)[0]
    return db.get(User, owner) if matches * 2 >= len(vectors) else None


def search(
    db: Session, query: np.ndarray, config: RuntimeSettings, top_k: int = 5,
    user_id: str | None = None,
) -> list[Match]:
    global _index, _index_key
    with recognition_lock:
        model = active_model(db)
        key = (model.name, model.embedding_dim)
        if _index is None or _index_key != key:
            try:
                index = build_index(settings.index_backend, model.embedding_dim)
            except ImportError as exc:
                raise HTTPException(503, "Install faiss-cpu or set INDEX_BACKEND=BRUTE_FORCE.") from exc
            _owners.clear()
            _prototypes.clear()
            records = db.query(FaceEmbeddingRecord).join(User).filter(
                FaceEmbeddingRecord.model_version == model.name,
                User.is_active.is_(True), User.needs_reenrollment.is_(False),
            )
            for record in records:
                vector = bytes_to_vector(record.vector)
                index.add(record.id, vector)
                _owners[record.id] = record.user_id
                _prototypes[record.id] = vector
            _index, _index_key = index, key
        groups: dict[str, list[float]] = {}
        if len(_index) == 0:
            return []
        if config.score_strategy == "mean":
            vectors: dict[str, list[np.ndarray]] = {}
            for record_id, owner in _owners.items():
                if user_id is None or user_id == owner:
                    vectors.setdefault(owner, []).append(_prototypes[record_id])
            for owner, prototypes in vectors.items():
                center = np.mean(prototypes, axis=0)
                norm = np.linalg.norm(center)
                if norm:
                    groups[owner] = [float(np.dot(query, center / norm))]
        else:
            for hit in _index.search(query, top_k=len(_index)):
                owner = _owners[hit.identity_id]
                if user_id is None or user_id == owner:
                    groups.setdefault(owner, []).append(hit.similarity)
        count = config.score_top_k if config.score_strategy == "top_k" else 1
        results = [Match(owner, float(np.clip(np.mean(scores[:count]), -1, 1))) for owner, scores in groups.items()]
        return sorted(results, key=lambda item: -item.similarity)[:top_k]
