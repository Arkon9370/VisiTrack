"""
core/liveness.py
-----------------
Anti-spoofing / liveness abstraction.

Challenge-response liveness: ask the person to turn their head and check that
the estimated pose moves that way. The kiosk also requires the turn to happen
gradually (see backend/capture.py), which stops a still photo and a quick swap
between two photos. A replayed video of the person turning, or a mask, can
still pass. This is not certified presentation-attack detection.
"""

from __future__ import annotations

import abc
import random
from dataclasses import dataclass

from .quality import PoseEstimate

CHALLENGES = ("turn_left", "turn_right", "look_up", "look_down")


@dataclass
class LivenessResult:
    is_live: bool
    confidence: float
    method: str
    detail: str = ""

    def to_dict(self) -> dict:
        return {
            "is_live": self.is_live,
            "confidence": self.confidence,
            "method": self.method,
            "detail": self.detail,
        }


class BaseLivenessDetector(abc.ABC):
    @abc.abstractmethod
    def predict(self, *args, **kwargs) -> LivenessResult:
        ...


class ChallengeResponseLiveness(BaseLivenessDetector):
    """
    Verifies that a sequence of estimated head poses actually moved in the
    direction requested by a randomly-issued challenge.

    Usage
    -----
    challenge = liveness.new_challenge()          # e.g. "turn_left"
    # ... collect PoseEstimate for each captured frame in the sequence ...
    result = liveness.predict(challenge, pose_sequence)
    """

    # Minimum yaw/pitch delta (degrees) between the first and last pose in
    # the sequence to count as a genuine directional move. Heuristic,
    # not calibrated against a labeled liveness dataset.
    MIN_DELTA_DEGREES = 8.0

    def new_challenge(self) -> str:
        return random.choice(CHALLENGES)

    def predict(self, challenge: str, pose_sequence: list[PoseEstimate | None]) -> LivenessResult:
        poses = [p for p in pose_sequence if p is not None]
        if len(poses) < 2:
            return LivenessResult(
                is_live=False,
                confidence=0.0,
                method="challenge_response",
                detail="insufficient_pose_samples",
            )

        first, last = poses[0], poses[-1]
        yaw_delta = last.yaw - first.yaw
        pitch_delta = last.pitch - first.pitch

        expected = {
            "turn_left": yaw_delta < -self.MIN_DELTA_DEGREES,
            "turn_right": yaw_delta > self.MIN_DELTA_DEGREES,
            "look_up": pitch_delta > self.MIN_DELTA_DEGREES,
            "look_down": pitch_delta < -self.MIN_DELTA_DEGREES,
        }
        matched = expected.get(challenge, False)
        magnitude = abs(yaw_delta) if "turn" in challenge else abs(pitch_delta)
        confidence = min(1.0, magnitude / (self.MIN_DELTA_DEGREES * 3)) if matched else 0.0

        return LivenessResult(
            is_live=matched,
            confidence=confidence,
            method="challenge_response",
            detail=f"challenge={challenge} yaw_delta={yaw_delta:.1f} pitch_delta={pitch_delta:.1f}",
        )
