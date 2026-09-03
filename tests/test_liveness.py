from __future__ import annotations

from core.liveness import ChallengeResponseLiveness
from core.quality import PoseEstimate


def test_new_challenge_returns_known_type():
    liveness = ChallengeResponseLiveness()
    challenge = liveness.new_challenge()
    assert challenge in ("turn_left", "turn_right", "look_up", "look_down")


def test_insufficient_samples_not_live():
    liveness = ChallengeResponseLiveness()
    result = liveness.predict("turn_left", [PoseEstimate(0, 0, 0)])
    assert result.is_live is False
    assert result.detail == "insufficient_pose_samples"


def test_matching_turn_left_direction_is_live():
    liveness = ChallengeResponseLiveness()
    poses = [PoseEstimate(yaw=5, pitch=0, roll=0), PoseEstimate(yaw=-20, pitch=0, roll=0)]
    result = liveness.predict("turn_left", poses)
    assert result.is_live is True
    assert result.method == "challenge_response"
    assert 0 < result.confidence <= 1.0


def test_wrong_direction_fails_liveness():
    liveness = ChallengeResponseLiveness()
    # challenge says turn_left (yaw should decrease) but yaw increases instead
    poses = [PoseEstimate(yaw=5, pitch=0, roll=0), PoseEstimate(yaw=20, pitch=0, roll=0)]
    result = liveness.predict("turn_left", poses)
    assert result.is_live is False
    assert result.confidence == 0.0


def test_static_pose_no_liveness():
    """A static face (as from a printed photo) shows no directional movement."""
    liveness = ChallengeResponseLiveness()
    poses = [PoseEstimate(yaw=3, pitch=1, roll=0) for _ in range(5)]
    result = liveness.predict(liveness.new_challenge(), poses)
    assert result.is_live is False


def test_none_poses_are_filtered_out():
    liveness = ChallengeResponseLiveness()
    poses = [None, PoseEstimate(yaw=5, pitch=0, roll=0), None, PoseEstimate(yaw=-20, pitch=0, roll=0)]
    result = liveness.predict("turn_left", poses)
    assert result.is_live is True
