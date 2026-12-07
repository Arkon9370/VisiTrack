"""Model evaluation, promotion staging and atomic activation."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

import numpy as np
from sqlalchemy.orm import Session

from evaluation.protocols import fit_scores, gallery_scores, lfw_scores
from training.data import image_bytes, metadata

from . import recognition_service as rs
from .models import AppState, AuditLog, FaceCrop, FaceEmbeddingRecord, Job, ModelVersion, User
from .runtime import BASELINE, active_model, runtime, seal, unseal


def _gallery_snapshot(db: Session) -> tuple[list[str], list[FaceCrop]]:
    users = [user.id for user in db.query(User).order_by(User.id)]
    crops = db.query(FaceCrop).join(User).filter(User.consent_at.is_not(None)).order_by(FaceCrop.id).all()
    return users, crops


def stage_promotion(
    db: Session, name: str, staged: Path, emit: Callable[[dict], None], override: bool,
) -> dict:
    model = db.query(ModelVersion).filter_by(name=name).one()
    if model.name != BASELINE and not (model.metrics or {}).get("beats_baseline") and not override:
        raise ValueError("The model did not beat baseline. Acknowledge the override before promotion.")
    users, crops = _gallery_snapshot(db)
    vectors: dict[str, list[list[float]]] = {}
    by_user: dict[str, list[FaceCrop]] = {user_id: [] for user_id in users}
    for crop in crops:
        by_user[crop.user_id].append(crop)
    for number, (user, images) in enumerate(by_user.items(), 1):
        vectors[user] = [rs.embed_crop(image_bytes(unseal(image.image)), model).tolist() for image in images]
        emit({"event": "reembed", "user_id": user, "status": "ready" if images else "needs_reenrollment",
              "progress": number / max(1, len(users))})
    staged.write_bytes(seal(json.dumps(vectors).encode("utf-8")))
    return {"model": name, "users": users, "crops": [row.id for row in crops],
            "source_model": active_model(db).name, "needs_reenrollment": sum(not v for v in vectors.values())}


def finalize_result(db: Session, job: Job, payload: dict) -> dict:
    from .queue import job_dir

    if job.kind == "train":
        db.add(ModelVersion(
            name=f"run-{job.id[:8]}", checkpoint_path=payload["checkpoint"], metrics=payload,
            training_dataset=payload["dataset_hash"], git_commit=payload["git_commit"],
        ))
    if job.kind == "evaluate":
        model = db.query(ModelVersion).filter_by(name=job.params["model"]).one()
        recorded = dict(model.metrics or {})
        recorded["last_evaluation"] = payload
        if job.params.get("calibrate"):
            if payload.get("synthetic") and model.name == BASELINE:
                raise ValueError("Synthetic scores cannot calibrate the deployment baseline.")
            model.threshold = payload["candidate"]["recommended_threshold"]
            recorded["calibration"] = payload
        model.metrics = recorded
    if job.kind == "promote":
        users, crops = _gallery_snapshot(db)
        if users != payload["users"] or [row.id for row in crops] != payload["crops"]:
            raise ValueError("Enrollment changed during re-embedding. Start promotion again with the updated gallery.")
        if active_model(db).name != payload["source_model"]:
            raise ValueError("The active model changed during re-embedding. Start promotion again.")
        name = payload["model"]
        vectors = json.loads(unseal((job_dir(job.id) / f"vectors-{job.attempt}.bin").read_bytes()))
        db.query(FaceEmbeddingRecord).filter_by(model_version=name).delete()
        for user in db.query(User):
            user.needs_reenrollment = not vectors[user.id]
            for values in vectors[user.id]:
                db.add(FaceEmbeddingRecord(
                    user_id=user.id, vector=rs.vector_to_bytes(np.asarray(values)), dim=len(values),
                    source_image_count=1, model_version=name,
                ))
        db.merge(AppState(key="model", value={"name": name, "previous": payload["source_model"]}))
        db.add(AuditLog(actor=job.actor, action="promote_model", target=name,
                        detail={"override": job.params["override"], "needs_reenrollment": payload["needs_reenrollment"]}))
        rs.invalidate_gallery()
        return {key: value for key, value in payload.items() if key not in {"users", "crops"}}
    return payload


def evaluate(
    db: Session, root: Path | None, model_name: str, strategy: str, target: str, far: float,
    emit: Callable[[dict], None],
) -> dict:
    models = [db.query(ModelVersion).filter_by(name=name).one() for name in (BASELINE, model_name)]
    datasets = None if root is None else metadata(root)
    if datasets and not datasets.get("preprocessed"):
        raise ValueError("Preprocess the evaluation dataset first.")
    if datasets and datasets.get("mock_aligned") and not (models[1].metrics or {}).get("synthetic"):
        raise ValueError("Mock-aligned data is only for testing.")
    rows = []
    if root is None:
        for crop in db.query(FaceCrop).join(User).filter(User.consent_at.is_not(None)).order_by(FaceCrop.id):
            rows.append((crop.user_id, crop.id, crop.image))
        protocol = "Local enrolled gallery/probe"
    elif datasets:
        lfw = datasets["purpose"] == "lfw"
        if not lfw:
            split_path = root / "splits.json"
            if not split_path.is_file():
                raise ValueError("A test identity split is required. Add images and preprocess again.")
            run_manifest = Path(models[1].checkpoint_path or "").parent / "run_config.json"
            if models[1].training_dataset == datasets["hash"] and run_manifest.is_file():
                test = set(json.loads(run_manifest.read_text())["split"]["test"])
            else:
                test = set(json.loads(split_path.read_text())["test"])
        else:
            test = set()
        for row in datasets["samples"]:
            if row.get("aligned") and (lfw or row["identity"] in test):
                rows.append((row["identity"], Path(row["filename"]).stem, root / row["aligned"]))
        protocol = "LFW official pairs, pooled ROC" if lfw else "Dataset held-out test identities"
    if len(rows) < 4:
        raise ValueError("Evaluation needs genuine and impostor pairs. Add consented images from multiple people.")
    top_k = runtime(db).score_top_k

    def scores(model: ModelVersion, index: int) -> dict:
        labels, keys, embeddings = [], [], []
        for i, (identity, key, image) in enumerate(rows, 1):
            body = image.read_bytes() if isinstance(image, Path) else image
            vector = rs.embed_crop(image_bytes(unseal(body)), model)
            labels.append(identity)
            keys.append(f"{identity}/{key}")
            embeddings.append(vector)
            if i % 20 == 0:
                emit({"progress": (index + i / len(rows)) / 2})
        details: dict = {}
        if root and protocol.startswith("LFW"):
            genuine, impostor, details = lfw_scores(root / "pairs.txt", dict(zip(keys, embeddings, strict=True)))
        else:
            genuine, impostor = gallery_scores(labels, embeddings, strategy, top_k)
            details["mean_embedding"] = fit_scores(*gallery_scores(labels, embeddings, "mean", top_k), target, far)
        return {**fit_scores(genuine, impostor, target, far), **details}

    results = [scores(model, i) for i, model in enumerate(models)]
    return {"protocol": protocol, "baseline": results[0], "candidate": results[1], "strategy": strategy, "top_k": top_k,
            "synthetic": bool(datasets and datasets.get("mock_aligned")), "target": target, "target_far": far}
