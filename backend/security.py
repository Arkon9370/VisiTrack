"""
backend/security.py
--------------------
Application/admin authentication — deliberately separate from biometric
recognition. Face recognition identifies an ATTENDANCE subject; it is never
treated as sufficient authorization for admin endpoints (user deletion,
threshold changes, viewing all attendance history, etc.).

Uses bcrypt password hashing (passlib) and JWT bearer tokens (python-jose).
`JWT_SECRET` MUST be overridden via environment variable outside local dev
— the default in core/config.py is explicitly a placeholder.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

from fastapi import Depends, HTTPException, status
from fastapi.security import OAuth2PasswordBearer
from jose import JWTError, jwt
from passlib.context import CryptContext
from sqlalchemy.orm import Session

from core.config import settings

from .db import get_db
from .models import AdminUser

pwd_context = CryptContext(schemes=["bcrypt"], deprecated="auto")
oauth2_scheme = OAuth2PasswordBearer(tokenUrl="/api/v1/auth/admin/login", auto_error=False)

ROLE_RANK = {"USER": 0, "MANAGER": 1, "ADMIN": 2}


def hash_password(password: str) -> str:
    return pwd_context.hash(password)


def verify_password(password: str, password_hash: str) -> bool:
    return pwd_context.verify(password, password_hash)


def create_access_token(subject: str, role: str) -> str:
    expire = datetime.now(timezone.utc) + timedelta(minutes=settings.jwt_expire_minutes)
    payload = {"sub": subject, "role": role, "exp": expire}
    return jwt.encode(payload, settings.jwt_secret, algorithm=settings.jwt_algorithm)


def decode_access_token(token: str) -> dict | None:
    try:
        return jwt.decode(token, settings.jwt_secret, algorithms=[settings.jwt_algorithm])
    except JWTError:
        return None


def get_current_admin(
    token: str | None = Depends(oauth2_scheme),
    db: Session = Depends(get_db),
) -> AdminUser:
    unauthorized = HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Not authenticated")
    if not token:
        raise unauthorized
    payload = decode_access_token(token)
    if not payload:
        raise unauthorized
    admin = db.query(AdminUser).filter(AdminUser.username == payload.get("sub")).first()
    if not admin or not admin.is_active:
        raise unauthorized
    return admin


def require_role(min_role: str):
    def _dependency(admin: AdminUser = Depends(get_current_admin)) -> AdminUser:
        if ROLE_RANK.get(admin.role, -1) < ROLE_RANK.get(min_role, 99):
            raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Insufficient role")
        return admin

    return _dependency
