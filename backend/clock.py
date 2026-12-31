from datetime import date, datetime, time, timedelta, timezone
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from sqlalchemy import DateTime
from sqlalchemy.engine import Dialect
from sqlalchemy.types import TypeDecorator
from tzlocal import get_localzone_name

from core.config import settings

# Dates outside this range overflow once shifted between time zones.
FIRST_DAY, LAST_DAY = date(1970, 1, 1), date(9998, 12, 31)


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def local_zone(override: str | None = None) -> ZoneInfo:
    name = override or settings.timezone
    if name:
        return ZoneInfo(name)
    try:
        detected = get_localzone_name()
        if detected:
            return ZoneInfo(detected)
    except (ZoneInfoNotFoundError, OSError, ValueError):
        pass
    return ZoneInfo("Asia/Kolkata")


def day_bounds(day: date, zone: ZoneInfo) -> tuple[datetime, datetime]:
    start = datetime.combine(day, time.min, zone)
    end = datetime.combine(day + timedelta(days=1), time.min, zone)
    return start.astimezone(timezone.utc), end.astimezone(timezone.utc)


class UTCDateTime(TypeDecorator[datetime]):
    """Store UTC with SQLite-compatible encoding and restore its UTC offset."""

    impl = DateTime
    cache_ok = True

    def process_bind_param(self, value: datetime | None, dialect: Dialect) -> datetime | None:
        if value is None:
            return None
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("A timezone-aware timestamp is required")
        return value.astimezone(timezone.utc).replace(tzinfo=None)

    def process_result_value(self, value: datetime | None, dialect: Dialect) -> datetime | None:
        if value is None:
            return None
        if value.tzinfo is None:
            return value.replace(tzinfo=timezone.utc)
        return value.astimezone(timezone.utc)
