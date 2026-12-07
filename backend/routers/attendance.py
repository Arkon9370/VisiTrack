from __future__ import annotations

from datetime import date

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile
from sqlalchemy.orm import Session

from core.config import settings

from .. import recognition_service as rs
from ..clock import day_bounds, local_zone, utc_now
from ..db import get_db
from ..limits import limit_kiosk
from ..models import AttendanceEvent, AuthenticationEvent, User
from ..schemas import AttendanceEventOut, RecognitionResult
from ..security import require_role

reader = Depends(require_role("MANAGER"))
router = APIRouter(prefix="/api/v1/attendance", tags=["attendance"])


def _last_event(db: Session, user_id: str) -> AttendanceEvent | None:
    return (
        db.query(AttendanceEvent)
        .filter(AttendanceEvent.user_id == user_id)
        .order_by(AttendanceEvent.timestamp.desc())
        .first()
    )


def _is_active(db: Session, user_id: str) -> bool:
    """
    Session state is derived from the attendance ledger itself (last event
    == LOGIN/AUTO_LOGOUT-preceding-none) rather than kept in an in-memory
    dict. This fixes the original design's weakness: an in-memory
    `_active_sessions` dict is lost on every server restart/redeploy and
    doesn't work across multiple backend instances; deriving state from the
    persisted, append-only event log is correct in both cases.
    """
    last = _last_event(db, user_id)
    return last is not None and last.event == "LOGIN"


def _identify_from_upload(db: Session, image: UploadFile) -> tuple[User | None, float | None, str]:
    """Returns (user_or_None, similarity_or_None, status_string)."""
    raw = image.file.read()
    pil_image = rs.load_image(raw)
    embedding, report = rs.assess_and_embed(pil_image)
    if embedding is None:
        return None, None, "low_quality" if report.get("face_detected") else "no_face"

    matches = rs.search(db, embedding, top_k=1)
    if not matches or matches[0].similarity < settings.face_match_threshold:
        return None, (matches[0].similarity if matches else None), "unknown"

    user = db.get(User, matches[0].identity_id)
    return user, matches[0].similarity, "success"


@router.post("/login", response_model=RecognitionResult, dependencies=[Depends(limit_kiosk)])
def login(image: UploadFile = File(...), db: Session = Depends(get_db)) -> RecognitionResult:
    if not rs.ml_stack_available():
        raise HTTPException(status_code=503, detail="ML stack not installed.")

    user, similarity, event_status = _identify_from_upload(db, image)
    db.add(
        AuthenticationEvent(
            user_id=user.id if user else None,
            status=event_status,
            similarity=similarity,
            threshold=settings.face_match_threshold,
            model_version=settings.model_version,
        )
    )

    if event_status != "success":
        db.commit()
        return RecognitionResult(
            status=event_status, similarity=similarity, threshold=settings.face_match_threshold,
            message="Login failed.",
        )

    if _is_active(db, user.id):
        # Auto-close a stale session before opening a new one, mirroring the
        # original AuthManager behaviour but via the persisted ledger.
        db.add(AttendanceEvent(user_id=user.id, event="AUTO_LOGOUT", similarity=similarity, model_version=settings.model_version))

    db.add(AttendanceEvent(user_id=user.id, event="LOGIN", similarity=similarity, model_version=settings.model_version))
    db.commit()

    return RecognitionResult(
        status="success", user_id=user.id, display_name=user.display_name,
        similarity=similarity, threshold=settings.face_match_threshold, message=f"Welcome, {user.display_name}!",
    )


@router.post("/logout", response_model=RecognitionResult, dependencies=[Depends(limit_kiosk)])
def logout(image: UploadFile = File(...), db: Session = Depends(get_db)) -> RecognitionResult:
    if not rs.ml_stack_available():
        raise HTTPException(status_code=503, detail="ML stack not installed.")

    user, similarity, event_status = _identify_from_upload(db, image)
    db.add(
        AuthenticationEvent(
            user_id=user.id if user else None,
            status=event_status,
            similarity=similarity,
            threshold=settings.face_match_threshold,
            model_version=settings.model_version,
        )
    )

    if event_status != "success":
        db.commit()
        return RecognitionResult(status=event_status, similarity=similarity, threshold=settings.face_match_threshold, message="Logout failed.")

    if not _is_active(db, user.id):
        db.commit()
        return RecognitionResult(
            status="unknown", user_id=user.id, display_name=user.display_name,
            message=f"{user.display_name} was not logged in.",
        )

    db.add(AttendanceEvent(user_id=user.id, event="LOGOUT", similarity=similarity, model_version=settings.model_version))
    db.commit()

    return RecognitionResult(
        status="success", user_id=user.id, display_name=user.display_name,
        similarity=similarity, threshold=settings.face_match_threshold, message=f"Goodbye, {user.display_name}!",
    )


@router.get("/today", response_model=list[AttendanceEventOut], dependencies=[reader])
def today(db: Session = Depends(get_db)) -> list[AttendanceEvent]:
    zone = local_zone()
    start, end = day_bounds(utc_now().astimezone(zone).date(), zone)
    return (
        db.query(AttendanceEvent)
        .filter(AttendanceEvent.timestamp >= start, AttendanceEvent.timestamp < end)
        .order_by(AttendanceEvent.timestamp.desc())
        .all()
    )


@router.get("/history", response_model=list[AttendanceEventOut], dependencies=[reader])
def history(
    start_date: date | None = None,
    end_date: date | None = None,
    db: Session = Depends(get_db),
) -> list[AttendanceEvent]:
    zone = local_zone()
    q = db.query(AttendanceEvent)
    if start_date:
        q = q.filter(AttendanceEvent.timestamp >= day_bounds(start_date, zone)[0])
    if end_date:
        q = q.filter(AttendanceEvent.timestamp < day_bounds(end_date, zone)[1])
    return q.order_by(AttendanceEvent.timestamp.desc()).limit(1000).all()


@router.get("/{user_id}", response_model=list[AttendanceEventOut], dependencies=[reader])
def user_history(user_id: str, db: Session = Depends(get_db)) -> list[AttendanceEvent]:
    if not db.get(User, user_id):
        raise HTTPException(status_code=404, detail="User not found")
    return (
        db.query(AttendanceEvent)
        .filter(AttendanceEvent.user_id == user_id)
        .order_by(AttendanceEvent.timestamp.desc())
        .all()
    )
