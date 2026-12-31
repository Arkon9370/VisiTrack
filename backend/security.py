"""
backend/security.py
--------------------
Application/admin authentication — deliberately separate from biometric
recognition. Face recognition identifies an ATTENDANCE subject; it is never
treated as sufficient authorization for admin endpoints (user deletion,
threshold changes, viewing all attendance history, etc.).

Uses bcrypt password hashing (passlib) and JWT bearer tokens (python-jose).
If `JWT_SECRET` is unset, a random key is generated once and kept in the data
directory. Known placeholder values are rejected in production.
"""

from __future__ import annotations

import os
import secrets
from datetime import datetime, timedelta, timezone
from functools import lru_cache

from fastapi import Depends, HTTPException, status
from fastapi.security import OAuth2PasswordBearer
from jose import JWTError, jwt
from passlib.context import CryptContext
from sqlalchemy.orm import Session

from core.config import settings

from .db import get_db
from .models import AdminUser

DEFAULT_SECRETS = {"", "dev-secret-change-me", "change-me-in-prod"}


@lru_cache(maxsize=1)
def signing_secret() -> str:
    if settings.jwt_secret not in DEFAULT_SECRETS:
        if settings.env == "production" and len(settings.jwt_secret) < 32:
            raise RuntimeError("JWT_SECRET must contain at least 32 characters in production")
        return settings.jwt_secret
    if settings.jwt_secret and settings.env == "production":
        raise RuntimeError("Replace the default JWT_SECRET before starting in production")
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    path = settings.data_dir / ".jwt-secret"
    try:
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except FileExistsError:
        pass
    else:
        with os.fdopen(fd, "w", encoding="ascii") as handle:
            handle.write(secrets.token_urlsafe(48))
    secret = path.read_text(encoding="ascii").strip()
    if len(secret) < 32 or secret in DEFAULT_SECRETS:
        raise RuntimeError("The local signing key is invalid. Replace the key before starting.")
    return secret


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
    return jwt.encode(payload, signing_secret(), algorithm=settings.jwt_algorithm)


def decode_access_token(token: str) -> dict | None:
    try:
        return jwt.decode(token, signing_secret(), algorithms=[settings.jwt_algorithm])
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
