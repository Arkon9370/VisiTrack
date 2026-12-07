from __future__ import annotations

import re

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from ..db import get_db
from ..models import AdminUser, AuditLog, User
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
    """Deleting a user is an admin-only, audited operation (see PRIVACY.md
    for what this does and does not remove — enrollment images on disk, if
    any, must be cleaned up separately by an operator script)."""
    user = db.get(User, user_id)
    if not user:
        raise HTTPException(status_code=404, detail="User not found")
    db.add(AuditLog(actor=admin.username, action="delete_user", target=user_id, detail={"display_name": user.display_name}))
    db.delete(user)
    db.commit()
