from __future__ import annotations

import csv
import io
import shutil
from collections import Counter
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import Response
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from core.config import settings
from core.embedder import weights_file

from ..clock import FIRST_DAY, LAST_DAY, day_bounds, local_zone, utc_now
from ..db import get_db
from ..models import AttendanceEvent, AuditLog, AuthenticationEvent, User
from ..recognition_service import ml_stack_available
from ..runtime import active_model, match_threshold, runtime
from ..security import require_role

router = APIRouter(prefix="/api/v1/admin", dependencies=[Depends(require_role("MANAGER"))])


ReportDate = Annotated[date | None, Query(ge=FIRST_DAY, le=LAST_DAY)]


def report_rows(db: Session, start: date | None, end: date | None, user_id: str | None) -> list[dict]:
    zone = local_zone(runtime(db).timezone)
    today = utc_now().astimezone(zone).date()
    start, end = start or end or today, end or today
    if end < start or (end - start).days > 366:
        raise HTTPException(422, "Choose a date range of at most one year.")
    query = select(AttendanceEvent, User.display_name, User.employee_id).join(User, User.id == AttendanceEvent.user_id).where(
        AttendanceEvent.timestamp >= day_bounds(start, zone)[0],
        AttendanceEvent.timestamp < day_bounds(end, zone)[1],
    )
    if user_id:
        query = query.where(AttendanceEvent.user_id == user_id)
    return [
        {"id": event.id, "person": name, "employee_id": employee_id, "user_id": event.user_id, "action": event.event,
         "timestamp": event.timestamp.astimezone(zone).isoformat(), "model": event.model_version}
        for event, name, employee_id in db.execute(query.order_by(AttendanceEvent.timestamp.desc()))
    ]


@router.get("/reports")
def reports(
    start: ReportDate = None, end: ReportDate = None, user_id: str | None = None,
    format: Literal["json", "csv", "xlsx"] = "json", db: Session = Depends(get_db),
):
    rows = report_rows(db, start, end, user_id)
    if format == "json":
        return rows
    headers = ("Employee ID", "Person", "Action", "Local timestamp", "Model")
    def safe_cell(value: str | None) -> str:
        text = value or ""
        if text.lstrip().startswith(("=", "+", "-", "@")) or text.startswith(("\r", "\n", "\t")):
            return "'" + text
        return text

    contents = [
        tuple(safe_cell(row[key]) for key in ("employee_id", "person", "action", "timestamp", "model"))
        for row in rows
    ]
    if format == "xlsx":
        from openpyxl import Workbook

        workbook = Workbook(write_only=True)
        sheet = workbook.create_sheet("Attendance")
        sheet.append(headers)
        for values in contents:
            sheet.append(values)
        target = io.BytesIO()
        workbook.save(target)
        data = target.getvalue()
        media = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
    else:
        stream = io.StringIO()
        writer = csv.writer(stream)
        writer.writerow(headers)
        writer.writerows(contents)
        data = stream.getvalue().encode("utf-8-sig")
        media = "text/csv"
    return Response(data, media_type=media, headers={"Content-Disposition": f'attachment; filename="attendance.{format}"'})


@router.get("/dashboard")
def dashboard(db: Session = Depends(get_db)) -> dict:
    config = runtime(db)
    zone = local_zone(config.timezone)
    day = utc_now().astimezone(zone).date()
    low, high = day_bounds(day, zone)
    cutoff = datetime.combine(day, config.work_start, zone) + timedelta(minutes=config.grace_minutes)
    events = report_rows(db, day, day, None)
    first: dict[str, datetime] = {}
    for row in reversed(events):
        if row["action"] == "LOGIN":
            first.setdefault(row["user_id"], datetime.fromisoformat(row["timestamp"]))
    attempt_rows = db.execute(select(AuthenticationEvent.status, func.count()).where(
        AuthenticationEvent.timestamp >= low, AuthenticationEvent.timestamp < high,
    ).group_by(AuthenticationEvent.status)).tuples()
    attempt_counts = {status: count for status, count in attempt_rows}
    latest = select(
        AttendanceEvent.id, AttendanceEvent.event, AttendanceEvent.timestamp, AttendanceEvent.user_id,
        func.row_number().over(partition_by=AttendanceEvent.user_id, order_by=AttendanceEvent.timestamp.desc()).label("n"),
    ).subquery()
    checked_in = [
        {"name": name, "time": timestamp.astimezone(zone).isoformat()}
        for name, timestamp in db.execute(select(User.display_name, latest.c.timestamp).join(
            latest, latest.c.user_id == User.id,
        ).where(latest.c.n == 1, latest.c.event == "LOGIN", User.is_active.is_(True)))
    ]
    active = {row[0] for row in db.execute(select(User.id).where(User.is_active.is_(True)))}
    present = active & first.keys()
    return {"timezone": config.timezone, "date": day, "present": len(present), "absent": len(active - present),
            "late": sum(first[user] > cutoff for user in present), "checked_in": checked_in,
            "attempts": attempt_counts, "timeline": events[:35],
            "daily_actions": dict(Counter(row["action"] for row in events))}


@router.get("/logs/{kind}")
def logs(
    kind: Literal["audit", "authentication"], filter: str | None = None, db: Session = Depends(get_db),
) -> list[dict]:
    zone = local_zone(runtime(db).timezone)
    if kind == "audit":
        audit = db.query(AuditLog)
        if filter:
            audit = audit.filter(AuditLog.action == filter)
        return [
            {"timestamp": entry.timestamp.astimezone(zone), "actor": entry.actor, "action": entry.action,
             "target": entry.target, "detail": entry.detail}
            for entry in audit.order_by(AuditLog.timestamp.desc()).limit(500)
        ]
    attempts = db.query(AuthenticationEvent)
    if filter:
        attempts = attempts.filter(AuthenticationEvent.status == filter)
    return [
        {"timestamp": entry.timestamp.astimezone(zone), "status": entry.status, "similarity": entry.similarity,
         "threshold": entry.threshold, "model": entry.model_version, "detail": entry.detail}
        for entry in attempts.order_by(AuthenticationEvent.timestamp.desc()).limit(500)
    ]


@router.get("/system")
def system(db: Session = Depends(get_db)) -> dict:
    import platform

    model, config = active_model(db), runtime(db)
    disk = shutil.disk_usage(settings.data_dir)
    device, vram = "cpu", None
    ram = None
    try:
        import psutil

        ram = psutil.virtual_memory().available
    except ImportError:
        pass
    if ml_stack_available() and not settings.mock_ml:
        import torch

        from core.device import device_name

        device = device_name(torch)
        if device == "cuda":
            vram = torch.cuda.get_device_properties(0).total_memory
    return {
        "model": model.name, "threshold": match_threshold(model, config), "timezone": config.timezone,
        "weights_ready": settings.mock_ml or (bool(model.checkpoint_path) and Path(model.checkpoint_path or "").is_file()) or weights_file().is_file(),
        "mock": settings.mock_ml, "ml_available": ml_stack_available(), "device": device,
        "free_bytes": disk.free, "disk_total_bytes": disk.total, "python": platform.python_version(),
        "platform": platform.system(), "available_ram_bytes": ram, "vram_bytes": vram,
        "suggested_batch_size": 8 if device == "cpu" else 24,
    }


@router.get("/doctor")
def doctor_report() -> dict[str, list[str]]:
    from visitrack.__main__ import diagnostics

    return {"lines": diagnostics()}
