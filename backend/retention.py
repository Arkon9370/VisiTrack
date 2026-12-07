from datetime import timedelta

from core.config import settings

from .clock import utc_now
from .db import SessionLocal
from .models import AuthenticationEvent, FaceCrop, Job
from .queue import ACTIVE
from .recognition_service import recognition_lock
from .runtime import runtime


def prune() -> None:
    from training.data import delete_subject

    with recognition_lock, SessionLocal.begin() as db:
        days = runtime(db).retention_days
        if days == 0 or db.query(Job.id).filter(Job.status.in_(ACTIVE)).first():
            return
        cutoff = utc_now() - timedelta(days=days)
        db.query(AuthenticationEvent).filter(AuthenticationEvent.timestamp < cutoff).delete()
        crops = db.query(FaceCrop).filter(FaceCrop.created_at < cutoff)
        subjects = {crop.user_id for crop in crops}
        if subjects:
            for manifest in (settings.data_dir / "datasets").glob("*/meta.json"):
                for person in subjects:
                    delete_subject(manifest.parent, person)
            crops.delete()
