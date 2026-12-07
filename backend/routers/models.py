from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from core.config import settings
from training.data import dataset_root, metadata

from ..clock import local_zone
from ..db import get_db
from ..models import AdminUser, AppState, ModelVersion
from ..queue import enqueue, serialize
from ..runtime import BASELINE, active_model, model_is_mock, runtime
from ..security import require_role

router = APIRouter(prefix="/api/v1/models", tags=["models"], dependencies=[Depends(require_role("MANAGER"))])
admin_role = Depends(require_role("ADMIN"))


@router.get("")
def registry(db: Session = Depends(get_db)) -> dict:
    active = active_model(db)
    zone = local_zone(runtime(db).timezone)
    state = db.get(AppState, "model")
    return {"active": active.name, "baseline": BASELINE, "previous": state.value.get("previous") if state else None,
            "models": [
                {"name": model.name, "created_at": model.created_at.astimezone(zone), "threshold": model.threshold,
                 "metrics": model.metrics, "dataset_hash": model.training_dataset, "git_commit": model.git_commit}
                for model in db.query(ModelVersion).order_by(ModelVersion.created_at)
            ]}


class Evaluation(BaseModel):
    dataset: str | None = None
    target: str = Field("eer", pattern="^(eer|far)$")
    far: float = Field(0.01, ge=0, le=1)
    calibrate: bool = False


@router.post("/{name}/evaluate", status_code=202)
def evaluate(name: str, payload: Evaluation, db: Session = Depends(get_db), admin: AdminUser = admin_role) -> dict:
    model = db.query(ModelVersion).filter_by(name=name).first()
    if model is None:
        raise HTTPException(404, "Model version not found")
    if model_is_mock(model) != settings.mock_ml:
        raise HTTPException(409, "Select a model for the current recognition mode.")
    if payload.dataset:
        try:
            if not metadata(dataset_root(payload.dataset)).get("preprocessed"):
                raise ValueError("Preprocess the dataset before evaluation")
        except (ValueError, OSError) as exc:
            raise HTTPException(422, str(exc)) from exc
    return serialize(enqueue(db, "evaluate", f"Evaluate {name}", {
        **payload.model_dump(), "model": name, "strategy": runtime(db).score_strategy,
    }, admin.username))


@router.post("/{name}/promote", status_code=202)
def promote(name: str, override: bool = False, db: Session = Depends(get_db),
            admin: AdminUser = admin_role) -> dict:
    model = db.query(ModelVersion).filter_by(name=name).first()
    if model is None:
        raise HTTPException(404, "Model version not found")
    if model_is_mock(model) != settings.mock_ml:
        raise HTTPException(409, "Select a model for the current recognition mode.")
    if name != BASELINE and not override and not (model.metrics or {}).get("beats_baseline"):
        raise HTTPException(409, "This model has not passed the baseline comparison. An audited override is required.")
    return serialize(enqueue(db, "promote", f"Activate {name}", {"model": name, "override": override}, admin.username))


@router.post("/rollback/current", status_code=202)
def rollback(db: Session = Depends(get_db), admin: AdminUser = admin_role) -> dict:
    state = db.get(AppState, "model")
    previous = state.value.get("previous") if state else None
    if not previous:
        raise HTTPException(409, "There is no previous active model")
    return promote(previous, True, db, admin)
