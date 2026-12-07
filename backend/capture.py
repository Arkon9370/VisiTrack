"""Short-lived state for kiosk sessions and server-issued pose challenges."""

from dataclasses import dataclass
from secrets import choice, token_urlsafe
from time import monotonic

from fastapi import HTTPException

from core.liveness import ChallengeResponseLiveness
from core.quality import PoseEstimate

from .recognition_service import recognition_lock

_liveness = ChallengeResponseLiveness()
_sessions: dict[str, "Capture"] = {}


@dataclass
class Capture:
    peer: str
    purpose: str
    deadline: float
    challenge: str
    baseline: PoseEstimate | None = None
    latest_user: str | None = None
    frames: int = 0
    last_frame: float = 0
    model_name: str | None = None
    verified: bool = False
    challenge_since: float = 0

    def pose_check(self, pose: dict | None, confidence: float) -> bool:
        if self.verified:
            return True
        if pose:
            sample = PoseEstimate(**pose)
            if self.baseline is None:
                self.baseline = sample
            result = _liveness.predict(self.challenge, [self.baseline, sample])
            self.verified = result.is_live and result.confidence >= confidence
        return self.verified

    def vote(self, identity: str | None) -> int:
        if identity is None:
            self.latest_user, self.frames = None, 0
            self.baseline, self.verified, self.challenge_since = None, False, 0
        elif identity != self.latest_user:
            if self.latest_user is not None:
                self.baseline, self.verified, self.challenge_since = None, False, 0
            self.latest_user, self.frames = identity, 1
        else:
            self.frames += 1
        return self.frames


def new_capture(peer: str, purpose: str) -> tuple[str, Capture]:
    with recognition_lock:
        now = monotonic()
        for key in [key for key, state in _sessions.items() if state.deadline < now]:
            _sessions.pop(key)
        if len(_sessions) >= 1024:
            raise HTTPException(429, "Too many capture sessions. Try again shortly.")
        token = token_urlsafe(24)
        state = Capture(peer, purpose, now + (240 if purpose == "enrollment" else 90), choice(("turn_left", "turn_right")))
        _sessions[token] = state
        return token, state


def read_capture(token: str, peer: str, purpose: str) -> Capture:
    state = _sessions.get(token)
    if state is None or state.deadline < monotonic() or (state.peer, state.purpose) != (peer, purpose):
        raise HTTPException(410, "Capture expired. Start a new capture.")
    return state


def finish_capture(token: str) -> None:
    _sessions.pop(token, None)
