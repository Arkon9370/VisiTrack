from __future__ import annotations

from threading import Lock

from fastapi import APIRouter, Depends, HTTPException, Request, status
from sqlalchemy.orm import Session

from ..db import get_db
from ..limits import RateLimiter, peer
from ..models import AdminUser, AuditLog
from ..schemas import AdminLoginRequest, AdminTokenOut, AdminUserOut
from ..security import create_access_token, get_current_admin, hash_password, verify_password

router = APIRouter(prefix="/api/v1/auth", tags=["auth"])
_login_ip = RateLimiter(25, 60)
_login_account = RateLimiter(5, 300)
_setup_lock = Lock()


@router.get("/setup")
def setup_status(db: Session = Depends(get_db)) -> dict[str, bool]:
    return {"required": db.query(AdminUser).filter_by(role="ADMIN").first() is None}


@router.post("/setup", status_code=201, response_model=AdminTokenOut)
def setup(payload: AdminLoginRequest, request: Request, db: Session = Depends(get_db)) -> AdminTokenOut:
    if peer(request) not in {"127.0.0.1", "::1", "testclient"}:
        raise HTTPException(403, "Create the first admin from this laptop")
    username = payload.username.strip()
    if not 1 <= len(username) <= 80 or not 12 <= len(payload.password.encode()) <= 72:
        raise HTTPException(422, "Enter a username and a password of 12 to 72 UTF-8 bytes")
    with _setup_lock:
        if not setup_status(db)["required"]:
            raise HTTPException(409, "An administrator already exists")
        db.add(AdminUser(username=username, password_hash=hash_password(payload.password), role="ADMIN"))
        db.add(AuditLog(actor=username, action="first_admin_created"))
        db.commit()
    return AdminTokenOut(access_token=create_access_token(username, "ADMIN"))


@router.post("/admin/login", response_model=AdminTokenOut)
def admin_login(payload: AdminLoginRequest, request: Request, db: Session = Depends(get_db)) -> AdminTokenOut:
    _login_ip.check(peer(request))
    account = payload.username.strip()
    _login_account.check(account.casefold())
    if len(payload.password.encode()) > 72:
        raise HTTPException(401, "Invalid credentials")
    admin = db.query(AdminUser).filter(AdminUser.username == account).first()
    if not admin or not admin.is_active or not verify_password(payload.password, admin.password_hash):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid credentials")
    _login_account.clear(account.casefold())
    token = create_access_token(subject=admin.username, role=admin.role)
    return AdminTokenOut(access_token=token)


@router.get("/admin/me", response_model=AdminUserOut)
def admin_me(admin: AdminUser = Depends(get_current_admin)) -> AdminUser:
    return admin
