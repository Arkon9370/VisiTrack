"""Import legacy local attendance and person records into the SQL ledger."""

from __future__ import annotations

import argparse
import csv
import json
import uuid
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from backend.db import SessionLocal, init_db
from backend.models import AttendanceEvent, AuditLog, User


def migrate_legacy(source: Path, timezone: str) -> tuple[int, int]:
    zone = ZoneInfo(timezone)
    people = json.loads((source / "users.json").read_text(encoding="utf-8"))
    if not isinstance(people, dict):
        raise ValueError("Expected the original users.json object")
    persons, events = 0, 0
    init_db()
    with SessionLocal.begin() as db:
        by_slug = {}
        for slug, data in people.items():
            person = db.query(User).filter_by(slug=slug).first()
            if person is None:
                person = User(
                    slug=slug, display_name=data["display_name"],
                    created_at=datetime.fromisoformat(data["registered_at"]).replace(tzinfo=zone),
                    needs_reenrollment=True,
                )
                db.add(person)
                db.flush()
                persons += 1
            by_slug[slug] = person.id
        for path in sorted((source / "attendance_logs").glob("*.csv")):
            with path.open(encoding="utf-8-sig", newline="") as handle:
                for number, row in enumerate(csv.DictReader(handle), 1):
                    user_id = by_slug.get(row["user_id"])
                    event = row["event"]
                    if not user_id or event not in {"LOGIN", "LOGOUT", "AUTO_LOGOUT"}:
                        continue
                    key = str(uuid.uuid5(uuid.NAMESPACE_URL, f"visitrack-legacy/{path.name}/{number}/{row}"))
                    if db.get(AttendanceEvent, key):
                        continue
                    timestamp = datetime.fromisoformat(f"{row['date']}T{row['time']}").replace(tzinfo=zone)
                    db.add(AttendanceEvent(id=key, user_id=user_id, event=event, timestamp=timestamp))
                    events += 1
        if persons or events:
            db.add(AuditLog(actor="operator", action="import_legacy", detail={"people": persons, "events": events}))
    return persons, events


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--timezone", required=True, help="Time zone of the original machine")
    args = parser.parse_args()
    people, events = migrate_legacy(args.source, args.timezone)
    print(f"Imported {people} people and {events} attendance events. Imported people require new consent and enrollment.")


if __name__ == "__main__":
    main()
