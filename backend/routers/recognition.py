from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from sqlalchemy.orm import Session

from core.config import settings

from .. import recognition_service as rs
from ..capture import finish_capture, new_capture, read_capture
from ..clock import utc_now
from ..db import get_db
from ..models import AdminUser, AuditLog, FaceCrop, FaceEmbeddingRecord, User
from ..runtime import active_model, match_threshold, runtime, seal
from ..schemas import RecognitionResult
from ..security import require_role
from .users import _slugify, clean_employee_id, same_name

router = APIRouter(
    prefix="/api/v1/recognition", tags=["recognition"], dependencies=[Depends(require_role("MANAGER"))],
)
admin_required = Depends(require_role("ADMIN"))
MIN_ENROLLMENT_IMAGES = 3


def _require_ml_stack() -> None:
    if not rs.ml_stack_available():
        raise HTTPException(503, "Install requirements-ml.txt to enable face recognition.")


@router.post("/enrollment-session")
def enrollment_session(admin: AdminUser = admin_required, db: Session = Depends(get_db)) -> dict:
    token, state = new_capture(admin.id, "enrollment")
    return {"capture_token": token, "challenge": state.challenge if runtime(db).liveness else None}


@router.post("/capture-preview", dependencies=[admin_required])
def capture_preview(
    image: UploadFile = File(...), db: Session = Depends(get_db),
) -> dict:
    import base64

    with rs.recognition_lock:
        vector, report, crop = rs.assess_and_embed(
            rs.load_image(image.file.read(rs.MAX_FRAME + 1)), active_model(db), runtime(db),
        )
    return {
        **report, "accepted": vector is not None,
        "preview": f"data:image/png;base64,{base64.b64encode(crop).decode('ascii')}" if crop else None,
    }


@router.post("/register", response_model=RecognitionResult, status_code=201)
def register(
    display_name: Annotated[str, Form(max_length=120)],
    images: list[UploadFile] = File(...),
    consent: bool = Form(False),
    store_crops: bool = Form(False),
    training_opt_in: bool = Form(False),
    user_id: str | None = Form(None),
    employee_id: str | None = Form(None),
    confirm_different_person: bool = Form(False),
    capture_token: str = Form(""),
    admin: AdminUser = admin_required,
    db: Session = Depends(get_db),
) -> RecognitionResult:
    _require_ml_stack()
    if not consent or (training_opt_in and not store_crops):
        raise HTTPException(422, "Record enrollment consent and enable crop storage before opting into training.")
    if not MIN_ENROLLMENT_IMAGES <= len(images) <= 12:
        raise HTTPException(422, "Provide between 3 and 12 enrollment images.")
    slug = _slugify(display_name)
    if not slug:
        raise HTTPException(422, "Enter a name containing letters or digits.")
    with rs.recognition_lock:
        config, model = runtime(db), active_model(db)
        user = db.get(User, user_id) if user_id else None
        if user_id and user is None:
            raise HTTPException(404, "Person not found")
        badge = user.employee_id if user and employee_id is None else clean_employee_id(db, employee_id, user_id)
        if badge is None and same_name(db, display_name, user_id):
            raise HTTPException(409, "Someone with this name is already enrolled. Add an employee ID to tell them apart.")
        state = read_capture(capture_token, admin.id, "enrollment") if config.liveness else None
        accepted, numbers = [], []
        for number, upload in enumerate(images, 1):
            image = rs.load_image(upload.file.read(rs.MAX_FRAME + 1))
            vector, report, crop = rs.assess_and_embed(image, model, config)
            if vector is not None:
                accepted.append((vector, crop))
                numbers.append(number)
            if state is not None:
                state.pose_check(report.get("pose"), settings.liveness_min_confidence)
        if state is not None and not state.verified:
            state.baseline = None
            raise HTTPException(422, f"The head turn was too small to confirm. Retake the {state.challenge.replace('_', ' ').capitalize()} photo and turn a little further.")
        if len(accepted) < MIN_ENROLLMENT_IMAGES:
            raise HTTPException(422, f"{len(accepted)} images passed quality checks. Capture at least 3 clear images.")
        vectors = [vector for vector, _crop in accepted]
        odd = rs.unlike_the_rest(vectors, settings.enrollment_min_similarity)
        if odd:
            if len(odd) * 2 >= len(accepted):
                raise HTTPException(422, "These photos do not look like one person. Capture them again with one person in view.")
            listed = ", ".join(str(numbers[i]) for i in odd)
            raise HTTPException(422, f"Photo {listed} does not look like the same person as the others. Retake it.")
        twin = rs.already_enrolled(db, vectors, match_threshold(model, config), config, user_id)
        if twin is not None and not confirm_different_person:
            raise HTTPException(409, {"code": "duplicate_face", "message":
                f"This face already matches {twin.display_name}. Re-enroll that person instead, or confirm that this is someone else."})
        if user is None:
            user = User(display_name=display_name.strip(), slug=slug)
            db.add(user)
            db.flush()
        else:
            if user.training_opt_in and not training_opt_in:
                from training.data import dataset_root, delete_subject

                from .datasets import ensure_no_jobs

                ensure_no_jobs(db)
                for manifest in dataset_root("0" * 32).parent.glob("*/meta.json"):
                    delete_subject(manifest.parent, user.id)
            user.embeddings.clear()
            db.query(FaceCrop).filter_by(user_id=user.id).delete()
        user.display_name, user.slug, user.employee_id = display_name.strip(), slug, badge
        user.consent_at = utc_now()
        user.training_opt_in = training_opt_in
        user.needs_reenrollment = False
        for vector, crop in accepted:
            user.embeddings.append(FaceEmbeddingRecord(
                vector=rs.vector_to_bytes(vector), dim=len(vector), model_version=model.name, source_image_count=1,
            ))
            if store_crops and crop is not None:
                db.add(FaceCrop(user_id=user.id, image=seal(crop)))
        db.add(AuditLog(actor=admin.username, action="reenroll" if user_id else "enroll", target=user.id,
                        detail={"count": len(accepted), "stored_crops": store_crops, "training": training_opt_in,
                                **({"confirmed_different_from": twin.id} if twin else {})}))
        db.commit()
        if state is not None:
            finish_capture(capture_token)
        rs.refresh_user(db, user.id, model.name)
        return RecognitionResult(
            status="success", user_id=user.id, display_name=user.display_name, model_version=model.name,
            message=f"Enrolled using {len(accepted)} of {len(images)} images.", count=len(accepted),
        )


def _recognize(image: UploadFile, db: Session, user_id: str | None = None) -> RecognitionResult:
    _require_ml_stack()
    with rs.recognition_lock:
        config, model = runtime(db), active_model(db)
        if user_id and db.get(User, user_id) is None:
            raise HTTPException(404, "Person not found")
        threshold = match_threshold(model, config)
        vector, report, _ = rs.assess_and_embed(
            rs.load_image(image.file.read(rs.MAX_FRAME + 1)), model, config,
        )
        if vector is None:
            return RecognitionResult(status="low_quality" if report["face_detected"] else "no_face",
                                     quality=report, threshold=threshold)
        hits = rs.search(db, vector, config, top_k=1, user_id=user_id)
        if not hits or hits[0].similarity < threshold:
            return RecognitionResult(status="unknown", threshold=threshold, quality=report,
                                     similarity=hits[0].similarity if hits else None, model_version=model.name)
        person = db.get(User, hits[0].identity_id)
        if person is None:
            return RecognitionResult(status="unknown")
        return RecognitionResult(status="success", display_name=person.display_name, user_id=person.id,
                                 similarity=hits[0].similarity, threshold=threshold,
                                 model_version=model.name, quality=report)


@router.post("/verify", response_model=RecognitionResult)
def verify(
    user_id: str = Form(...), image: UploadFile = File(...), db: Session = Depends(get_db),
) -> RecognitionResult:
    return _recognize(image, db, user_id)


@router.post("/identify", response_model=RecognitionResult)
def identify(image: UploadFile = File(...), db: Session = Depends(get_db)) -> RecognitionResult:
    return _recognize(image, db)
