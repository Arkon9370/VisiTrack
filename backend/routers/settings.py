from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from ..db import get_db
from ..models import AdminUser, AppState, AuditLog
from ..retention import prune
from ..runtime import RuntimeSettings, encryption, runtime
from ..security import require_role

router = APIRouter(prefix="/api/v1/settings", tags=["settings"])


@router.get("")
def read_settings(
    db: Session = Depends(get_db),
    admin: AdminUser = Depends(require_role("MANAGER")),
) -> dict:
    return {**runtime(db).model_dump(mode="json"), "encryption_enabled": encryption() is not None}


@router.put("")
def update_settings(
    config: RuntimeSettings,
    db: Session = Depends(get_db),
    admin: AdminUser = Depends(require_role("ADMIN")),
) -> RuntimeSettings:
    value = config.model_dump(mode="json")
    db.merge(AppState(key="settings", value=value))
    db.add(AuditLog(actor=admin.username, action="update_settings", detail=value))
    db.commit()
    prune()
    return config
