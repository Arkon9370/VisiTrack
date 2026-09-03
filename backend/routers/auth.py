from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from ..db import get_db
from ..models import AdminUser
from ..schemas import AdminLoginRequest, AdminTokenOut, AdminUserOut
from ..security import create_access_token, get_current_admin, verify_password

router = APIRouter(prefix="/api/v1/auth", tags=["auth"])


@router.post("/admin/login", response_model=AdminTokenOut)
def admin_login(payload: AdminLoginRequest, db: Session = Depends(get_db)) -> AdminTokenOut:
    admin = db.query(AdminUser).filter(AdminUser.username == payload.username).first()
    if not admin or not admin.is_active or not verify_password(payload.password, admin.password_hash):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid credentials")
    token = create_access_token(subject=admin.username, role=admin.role)
    return AdminTokenOut(access_token=token)


@router.get("/admin/me", response_model=AdminUserOut)
def admin_me(admin: AdminUser = Depends(get_current_admin)) -> AdminUser:
    return admin
