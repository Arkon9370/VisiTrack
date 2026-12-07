from __future__ import annotations

import re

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
    slug = re.sub(r"[^\w\s-]", "", name.strip())
    slug = re.sub(r"\s+", "_", slug)
    return slug.upper()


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
    is_active: bool,
    db: Session = Depends(get_db),
    admin: AdminUser = Depends(require_role("ADMIN")),
) -> User:
    with rs.recognition_lock:
        user = db.get(User, user_id)
        if user is None:
            raise HTTPException(404, "Person not found")
        model = active_model(db)
        user.is_active = is_active
        db.add(AuditLog(actor=admin.username, action="activate_user" if is_active else "deactivate_user", target=user_id))
        db.commit()
        rs.refresh_user(db, user_id, model.name)
        return user
