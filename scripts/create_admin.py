#!/usr/bin/env python3
"""
scripts/create_admin.py
------------------------
Creates (or updates the password of) an admin account for the FastAPI
backend. There is deliberately no self-service admin signup endpoint —
admin accounts are provisioned out-of-band by whoever operates the
deployment.

Usage:
    python -m scripts.create_admin --username admin --password 'change-me' --role ADMIN
"""

from __future__ import annotations

import argparse
import getpass

from backend.db import SessionLocal, init_db
from backend.models import AdminUser
from backend.security import hash_password


def main() -> None:
    parser = argparse.ArgumentParser(description="Create or update a VisiTrack admin account.")
    parser.add_argument("--username", required=True)
    parser.add_argument("--password", default=None, help="If omitted, you'll be prompted (safer: avoids shell history).")
    parser.add_argument("--role", choices=["ADMIN", "MANAGER", "USER"], default="ADMIN")
    args = parser.parse_args()

    password = args.password or getpass.getpass("Password: ")
    if len(password) < 8:
        raise SystemExit("Password must be at least 8 characters.")

    init_db()
    db = SessionLocal()
    try:
        existing = db.query(AdminUser).filter(AdminUser.username == args.username).first()
        if existing:
            existing.password_hash = hash_password(password)
            existing.role = args.role
            existing.is_active = True
            action = "Updated"
        else:
            db.add(AdminUser(username=args.username, password_hash=hash_password(password), role=args.role))
            action = "Created"
        db.commit()
        print(f"{action} admin user '{args.username}' with role {args.role}.")
    finally:
        db.close()


if __name__ == "__main__":
    main()
