from __future__ import annotations

import re
import unicodedata

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from .. import recognition_service as rs
from ..db import get_db
from ..models import AdminUser, AttendanceEvent, AuditLog, AuthenticationEvent, FaceCrop, User
from ..runtime import active_model
from ..schemas import UserOut
from ..security import require_role

router = APIRouter(prefix="/api/v1/users", tags=["users"], dependencies=[Depends(require_role("MANAGER"))])


def _slugify(name: str) -> str:
    """Normalise a name for comparison. Keeps vowel signs, so राम and रमी stay different."""
    text = unicodedata.normalize("NFC", name.strip())
    kept = "".join(c for c in text if c in "_-" or c.isspace() or unicodedata.category(c)[0] in "LMN")
    return re.sub(r"\s+", "_", kept.strip()).upper() if any(c.isalnum() for c in kept) else ""


def same_name(db: Session, name: str, exclude: str | None = None) -> bool:
    slug = _slugify(name)
    return any(_slugify(row.display_name) == slug for row in db.query(User) if row.id != exclude)


def clean_employee_id(db: Session, value: str | None, exclude: str | None = None) -> str | None:
    """Trim an employee ID and make sure nobody else has it. Blank means none."""
    text = unicodedata.normalize("NFC", value or "").strip()
    if not text:
        return None
    if len(text) > 40 or not text.isprintable():
        raise HTTPException(422, "Use an employee ID of up to 40 characters.")
    if any(other.casefold() == text.casefold() for (row_id, other) in db.query(User.id, User.employee_id)
           if other and row_id != exclude):
        raise HTTPException(409, "That employee ID belongs to someone else.")
    return text


@router.get("", response_model=list[UserOut])
def list_users(db: Session = Depends(get_db)) -> list[User]:
    return db.query(User).order_by(User.created_at.desc()).all()


@router.get("/{user_id}", response_model=UserOut)
def get_user(user_id: str, db: Session = Depends(get_db)) -> User:
    user = db.get(User, user_id)
    if not user:
        raise HTTPException(status_code=404, detail="User not found")
    return user


@router.delete("/{user_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_user(
    user_id: str,
    db: Session = Depends(get_db),
    admin: AdminUser = Depends(require_role("ADMIN")),
) -> None:
    with rs.recognition_lock:
        user = db.get(User, user_id)
        if not user:
            raise HTTPException(status_code=404, detail="User not found")
        from training.data import dataset_root, delete_subject

        from .datasets import ensure_no_jobs

        ensure_no_jobs(db)
        for manifest in dataset_root("0" * 32).parent.glob("*/meta.json"):
            delete_subject(manifest.parent, user_id)
        model_name = active_model(db).name
        for table in (AttendanceEvent, AuthenticationEvent, FaceCrop):
            db.query(table).filter_by(user_id=user_id).delete()
        db.query(AuditLog).filter_by(target=user_id).delete()
        db.add(AuditLog(actor=admin.username, action="delete_user"))
        db.delete(user)
        db.commit()
        rs.refresh_user(db, user_id, model_name)


@router.patch("/{user_id}", response_model=UserOut)
def update_user(
    user_id: str,
    is_active: bool | None = None,
    employee_id: str | None = None,
    db: Session = Depends(get_db),
    admin: AdminUser = Depends(require_role("ADMIN")),
) -> User:
    with rs.recognition_lock:
        user = db.get(User, user_id)
        if user is None:
            raise HTTPException(404, "Person not found")
        model = active_model(db)
        if is_active is not None:
            user.is_active = is_active
            db.add(AuditLog(actor=admin.username, action="activate_user" if is_active else "deactivate_user", target=user_id))
        if employee_id is not None:
            value = clean_employee_id(db, employee_id, user_id)
            if value is None and same_name(db, user.display_name, user_id):
                raise HTTPException(409, "Someone else has this name. Keep an employee ID to tell them apart.")
            user.employee_id = value
            db.add(AuditLog(actor=admin.username, action="set_employee_id", target=user_id))
        db.commit()
        rs.refresh_user(db, user_id, model.name)
        return user
