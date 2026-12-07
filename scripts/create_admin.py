#!/usr/bin/env python3
"""
scripts/create_admin.py
------------------------
Create or update an admin account from the local command line.

Usage:
    python -m scripts.create_admin --username admin --role ADMIN
"""

from __future__ import annotations

import argparse
import getpass

from backend.db import SessionLocal, init_db
from backend.models import AdminUser, AuditLog
from backend.security import hash_password


def create_admin(username: str, password: str | None = None, role: str = "ADMIN") -> None:
    username = username.strip()
    password = password or getpass.getpass("Password: ")
    if not 1 <= len(username) <= 80 or not 12 <= len(password.encode()) <= 72:
        raise ValueError("Enter a username and a password of 12 to 72 UTF-8 bytes.")
    init_db()
    db = SessionLocal()
    try:
        existing = db.query(AdminUser).filter(AdminUser.username == username).first()
        if existing:
            existing.password_hash = hash_password(password)
            existing.role = role
            existing.is_active = True
            action = "Updated"
        else:
            db.add(AdminUser(username=username, password_hash=hash_password(password), role=role))
            action = "Created"
        db.add(AuditLog(actor="operator", action="update_admin" if existing else "create_admin", target=username))
        db.commit()
        print(f"{action} admin user '{username}' with role {role}.")
    finally:
        db.close()



def main() -> None:
    parser = argparse.ArgumentParser(description="Create or update a VisiTrack admin account.")
    parser.add_argument("--username", required=True)
    parser.add_argument("--password", default=None, help="Omit to avoid storing the password in shell history.")
    parser.add_argument("--role", choices=["ADMIN", "MANAGER", "USER"], default="ADMIN")
    args = parser.parse_args()
    create_admin(args.username, args.password, args.role)


if __name__ == "__main__":
    main()
