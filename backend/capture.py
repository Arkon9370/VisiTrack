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
# Largest yaw change between two kiosk frames that still looks like one head
# turning. It is below the movement a challenge needs, so swapping one photo for
# another can never complete a challenge in a single jump.
MAX_YAW_STEP = 12.0
LIFETIME = {"enrollment": 900}


@dataclass
class Capture:
    peer: str
    purpose: str
    deadline: float
    challenge: str
    baseline: PoseEstimate | None = None
    last_pose: PoseEstimate | None = None
    latest_user: str | None = None
    frames: int = 0
    last_frame: float = 0
    model_name: str | None = None
    verified: bool = False
    challenge_since: float = 0

    def reset_liveness(self) -> None:
        self.baseline, self.last_pose = None, None
        self.verified, self.challenge_since = False, 0

    def pose_check(self, pose: dict | None, confidence: float, *, continuous: bool = False) -> bool:
        """Track the requested turn. Kiosk frames must also show it happening gradually."""
        if self.verified:
            return True
        if pose:
            sample = PoseEstimate(**pose)
            jumped = (
                continuous and self.last_pose is not None
                and abs(sample.yaw - self.last_pose.yaw) > MAX_YAW_STEP
            )
            self.last_pose = sample
            if self.baseline is None or jumped:
                self.baseline = sample
            elif continuous and (sample.yaw > self.baseline.yaw) == (self.challenge == "turn_left"):
                # Returning towards the start lets the person try the turn again.
                self.baseline = sample
            result = _liveness.predict(self.challenge, [self.baseline, sample])
            self.verified = result.is_live and result.confidence >= confidence
        return self.verified

    def vote(self, identity: str | None) -> int:
        if identity is None:
            self.latest_user, self.frames = None, 0
            self.reset_liveness()
        elif identity != self.latest_user:
            if self.latest_user is not None:
                self.reset_liveness()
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
        state = Capture(peer, purpose, now + LIFETIME.get(purpose, 90), choice(("turn_left", "turn_right")))
        _sessions[token] = state
        return token, state


def read_capture(token: str, peer: str, purpose: str) -> Capture:
    state = _sessions.get(token)
    if state is None or state.deadline < monotonic() or (state.peer, state.purpose) != (peer, purpose):
        raise HTTPException(410, "Capture expired. Start a new capture.")
    return state


def finish_capture(token: str) -> None:
    _sessions.pop(token, None)
