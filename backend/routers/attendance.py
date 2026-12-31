from __future__ import annotations

from datetime import date
from typing import Annotated

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, Request, UploadFile
from sqlalchemy.orm import Session

from .. import recognition_service as rs
from ..clock import FIRST_DAY, LAST_DAY, day_bounds, local_zone, utc_now
from ..db import get_db
from ..limits import limit_kiosk, peer
from ..models import AttendanceEvent, User
from ..runtime import runtime
from ..schemas import AttendanceEventOut, RecognitionResult
from ..security import require_role
from .kiosk import process_frame

reader = Depends(require_role("MANAGER"))
router = APIRouter(prefix="/api/v1/attendance", tags=["attendance"])


@router.post("/login", response_model=RecognitionResult, dependencies=[Depends(limit_kiosk)])
def login(request: Request, image: UploadFile = File(...), token: str = Form(""),
          db: Session = Depends(get_db)) -> RecognitionResult:
    return process_frame(db, "LOGIN", token, peer(request), image.file.read(rs.MAX_FRAME + 1))


@router.post("/logout", response_model=RecognitionResult, dependencies=[Depends(limit_kiosk)])
def logout(request: Request, image: UploadFile = File(...), token: str = Form(""),
           db: Session = Depends(get_db)) -> RecognitionResult:
    return process_frame(db, "LOGOUT", token, peer(request), image.file.read(rs.MAX_FRAME + 1))


@router.get("/today", response_model=list[AttendanceEventOut], dependencies=[reader])
def today(db: Session = Depends(get_db)) -> list[AttendanceEvent]:
    zone = local_zone(runtime(db).timezone)
    start, end = day_bounds(utc_now().astimezone(zone).date(), zone)
    return (
        db.query(AttendanceEvent)
        .filter(AttendanceEvent.timestamp >= start, AttendanceEvent.timestamp < end)
        .order_by(AttendanceEvent.timestamp.desc())
        .all()
    )


@router.get("/history", response_model=list[AttendanceEventOut], dependencies=[reader])
def history(
    start_date: Annotated[date | None, Query(ge=FIRST_DAY, le=LAST_DAY)] = None,
    end_date: Annotated[date | None, Query(ge=FIRST_DAY, le=LAST_DAY)] = None,
    db: Session = Depends(get_db),
) -> list[AttendanceEvent]:
    zone = local_zone(runtime(db).timezone)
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
