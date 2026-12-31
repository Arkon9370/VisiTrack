from datetime import datetime
from time import monotonic
from urllib.parse import urlsplit

from fastapi import (
    APIRouter,
    Depends,
    File,
    Form,
    HTTPException,
    Request,
    UploadFile,
    WebSocket,
    WebSocketDisconnect,
)
from sqlalchemy.orm import Session
from starlette.concurrency import run_in_threadpool

from core.config import settings

from .. import recognition_service as rs
from ..capture import finish_capture, new_capture, read_capture
from ..clock import local_zone, utc_now
from ..db import SessionLocal, get_db
from ..limits import kiosk_limit, limit_kiosk, peer
from ..models import AttendanceEvent, AuthenticationEvent, User
from ..runtime import active_model, match_threshold, runtime
from ..schemas import RecognitionResult

router = APIRouter(prefix="/api/v1/kiosk", tags=["kiosk"])
ACTIONS = {"check-in": "LOGIN", "check-out": "LOGOUT"}


def _action(action: str) -> str:
    if action not in ACTIONS:
        raise HTTPException(404, "Choose check-in or check-out")
    return ACTIONS[action]


@router.post("/session/{action}", dependencies=[Depends(limit_kiosk)])
def start(action: str, request: Request, db: Session = Depends(get_db)) -> dict:
    token, state = new_capture(peer(request), _action(action))
    config = runtime(db)
    return {"token": token, "challenge": state.challenge if config.liveness else None, "fps": config.frame_rate, "timezone": config.timezone}


def process_frame(db: Session, event: str, token: str, host: str, data: bytes) -> RecognitionResult:
    if not rs.ml_stack_available():
        raise HTTPException(503, "Install requirements-ml.txt and prepare the face model from System.")
    with rs.recognition_lock:
        config, model = runtime(db), active_model(db)
        state = read_capture(token, host, event)
        if state.model_name != model.name:
            state.vote(None)
            state.model_name = model.name
        now = monotonic()
        if now - state.last_frame < 0.85 / config.frame_rate:
            return RecognitionResult(status="waiting", message="Waiting for the next frame")
        state.last_frame = now
        threshold = match_threshold(model, config)
        vector, quality, _crop = rs.assess_and_embed(rs.load_image(data), model, config)
        status = "low_quality" if quality["face_detected"] else "no_face"
        similarity = None
        person = None
        if vector is not None:
            hits = rs.search(db, vector, config, top_k=1)
            if hits:
                similarity = hits[0].similarity
                if similarity >= threshold:
                    person = db.get(User, hits[0].identity_id)
            status = "unknown"
        if status == "low_quality":
            # Turning the head blurs a frame or two. Restart the vote and keep the movement seen so far.
            state.frames = 0
            votes = 0
        else:
            votes = state.vote(person.id if person else None)
        challenge = state.challenge if config.liveness else None
        result = RecognitionResult(status=status, quality=quality)
        if person is not None:
            if config.liveness and not state.pose_check(
                quality.get("pose"), settings.liveness_min_confidence, continuous=True,
            ):
                state.challenge_since = state.challenge_since or now
                if now - state.challenge_since < 14:
                    result.status, result.challenge = "liveness_required", challenge
                    result.message = f"Slowly turn your head to your {state.challenge.removeprefix('turn_')}"
                    return result
                result.status = "spoof_rejected"
                result.message = "Could not verify the requested movement. Try again."
                finish_capture(token)
            elif votes < config.vote_frames:
                result.status = "verifying"
                result.message = f"Hold steady ({votes}/{config.vote_frames})"
                return result
            else:
                last = db.query(AttendanceEvent).filter_by(user_id=person.id).order_by(
                    AttendanceEvent.timestamp.desc(), AttendanceEvent.id.desc(),
                ).first()
                timestamp = utc_now()
                zone = local_zone(config.timezone)
                previous = last.timestamp.astimezone(zone) if last else None
                stale = (
                    event == "LOGIN" and last is not None and last.event == "LOGIN"
                    and previous is not None and previous.date() < timestamp.astimezone(zone).date()
                )
                if last and last.event == event and not stale:
                    if (timestamp - last.timestamp).total_seconds() < config.cooldown_seconds:
                        result.status, result.message = "cooldown", "This attendance event was recorded recently."
                    else:
                        result.status = "already_recorded"
                        result.message = "Already checked in." if event == "LOGIN" else "Already checked out."
                elif event == "LOGOUT" and (last is None or last.event != "LOGIN"):
                    result.status, result.message = "already_recorded", "No active check-in."
                else:
                    if stale and previous is not None:
                        closed = max(previous, datetime.combine(previous.date(), config.work_end, zone))
                        db.add(AttendanceEvent(user_id=person.id, event="AUTO_LOGOUT",
                                               model_version=model.name, timestamp=closed))
                    db.add(AttendanceEvent(user_id=person.id, event=event, similarity=similarity,
                                           model_version=model.name, timestamp=timestamp))
                    result.status = "success"
                    result.display_name = person.display_name
                    result.timestamp = timestamp
                    result.message = "Checked in" if event == "LOGIN" else "Checked out"
                finish_capture(token)
        elif status == "unknown":
            result.message = "Face not recognized"
        db.add(AuthenticationEvent(
            user_id=person.id if person else None, status=result.status,
            similarity=similarity, threshold=threshold, model_version=model.name,
            detail={"action": event, "reasons": quality["reasons"]},
        ))
        db.commit()
        return result


@router.post("/{action}", response_model=RecognitionResult, dependencies=[Depends(limit_kiosk)])
def frame(
    action: str, request: Request, image: UploadFile = File(...), token: str = Form(""),
    db: Session = Depends(get_db),
) -> RecognitionResult:
    return process_frame(db, _action(action), token, peer(request), image.file.read(rs.MAX_FRAME + 1))


def _socket_frame(action: str, token: str, host: str, raw: bytes) -> dict:
    kiosk_limit.check(host)
    with SessionLocal() as db:
        return process_frame(db, _action(action), token, host, raw).model_dump(mode="json")


@router.websocket("/stream/{action}/{token}")
async def stream(socket: WebSocket, action: str, token: str) -> None:
    origin = socket.headers.get("origin")
    if socket.url.hostname not in settings.allowed_hosts or not origin or (
        urlsplit(origin).netloc != socket.headers.get("host") and origin not in settings.cors_origins
    ):
        await socket.close(code=1008)
        return
    await socket.accept()
    host = socket.client.host if socket.client else "unknown"
    try:
        while True:
            message = await socket.receive()
            if message["type"] == "websocket.disconnect":
                return
            data = message.get("bytes")
            if data is None:
                raise HTTPException(422, "Send camera frames as binary JPEG or PNG data")
            response = await run_in_threadpool(_socket_frame, action, token, host, data)
            await socket.send_json(response)
            if response["status"] in {"success", "already_recorded", "cooldown", "spoof_rejected"}:
                await socket.close()
                return
    except WebSocketDisconnect:
        return
    except HTTPException as exc:
        await socket.send_json({"status": "error", "message": exc.detail})
        await socket.close(code=1008)
