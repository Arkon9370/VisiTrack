"""
core/liveness.py
-----------------
Anti-spoofing / liveness abstraction.

Honesty note: this module implements **challenge-response liveness**
(ask the user to turn left/right/up/down across a short frame sequence and
check that estimated pose actually moves the requested way). This is a
practical, dependency-light approach that raises the bar against a static
printed photo, but it is NOT a certified presentation-attack-detection
(PAD) system and will not reliably catch a played video of the enrolled
user performing the same motions, or a 3D mask. Document this limitation
wherever `LivenessDetector` is used — do not describe it as
spoof-proof.

The interface is designed so a learned PAD model (e.g. a CNN classifier
trained on live vs. spoof datasets such as CASIA-FASD/OULU-NPU) could be
dropped in later as `LearnedLivenessDetector` without changing callers.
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
