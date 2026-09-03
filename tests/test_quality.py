from __future__ import annotations

import numpy as np
from PIL import Image

from core.quality import FaceQualityChecker, estimate_pose_from_landmarks


def _solid_image(size=(200, 200), color=(128, 128, 128)) -> Image.Image:
    return Image.new("RGB", size, color)


def _noisy_image(size=(200, 200), seed=0) -> Image.Image:
    rng = np.random.default_rng(seed)
    arr = rng.integers(0, 255, (size[1], size[0], 3), dtype=np.uint8)
    return Image.fromarray(arr)


def test_no_face_detected_fails_quality():
    checker = FaceQualityChecker()
    report = checker.assess(_solid_image(), box=None)
    assert report.face_detected is False
    assert report.quality_passed is False
    assert "no_face_detected" in report.reasons


def test_flat_solid_face_is_flagged_blurry():
    """A perfectly flat-color crop has zero edge variance -> should fail the blur gate."""
    checker = FaceQualityChecker(min_blur_score=1.0)
    img = _solid_image((200, 200), color=(120, 120, 120))
    report = checker.assess(img, box=[50, 50, 150, 150], detection_confidence=0.99)
    assert report.face_detected is True
    assert "too_blurry" in report.reasons
    assert report.quality_passed is False


def test_noisy_face_passes_blur_gate():
    checker = FaceQualityChecker(min_blur_score=1.0, min_brightness=0, max_brightness=255, min_face_size_ratio=0.0)
    img = _noisy_image((200, 200))
    report = checker.assess(img, box=[10, 10, 190, 190], detection_confidence=0.99)
    assert "too_blurry" not in report.reasons


def test_too_dark_and_overexposed():
    checker = FaceQualityChecker(min_brightness=40, max_brightness=235, min_blur_score=0, min_face_size_ratio=0.0)
    dark = checker.assess(_solid_image(color=(5, 5, 5)), box=[0, 0, 200, 200], detection_confidence=0.99)
    assert "too_dark" in dark.reasons

    bright = checker.assess(_solid_image(color=(250, 250, 250)), box=[0, 0, 200, 200], detection_confidence=0.99)
    assert "overexposed" in bright.reasons


def test_face_too_small():
    checker = FaceQualityChecker(min_face_size_ratio=0.5, min_blur_score=0, min_brightness=0, max_brightness=255)
    img = _noisy_image((200, 200))
    # a tiny 10x10 box in a 200x200 frame is a 0.25% area ratio, well under 50%
    report = checker.assess(img, box=[0, 0, 10, 10], detection_confidence=0.99)
    assert "face_too_small" in report.reasons


def test_low_detection_confidence_flagged():
    checker = FaceQualityChecker(min_detection_confidence=0.9, min_blur_score=0, min_brightness=0, max_brightness=255, min_face_size_ratio=0.0)
    img = _noisy_image((200, 200))
    report = checker.assess(img, box=[0, 0, 200, 200], detection_confidence=0.5)
    assert "low_detection_confidence" in report.reasons


def test_pose_estimate_from_landmarks_frontal_is_near_zero():
    # symmetric landmarks: eyes level, nose centered -> near-zero yaw/roll
    landmarks = np.array([[60, 80], [140, 80], [100, 120], [70, 150], [130, 150]])
    pose = estimate_pose_from_landmarks(landmarks)
    assert pose is not None
    assert abs(pose.yaw) < 1.0
    assert abs(pose.roll) < 1.0


def test_pose_estimate_returns_none_without_landmarks():
    assert estimate_pose_from_landmarks(None) is None


def test_extreme_yaw_pose_rejected():
    checker = FaceQualityChecker(max_abs_yaw=10.0, min_blur_score=0, min_brightness=0, max_brightness=255, min_face_size_ratio=0.0)
    img = _noisy_image((200, 200))
    # nose far to one side relative to eye midpoint -> large yaw
    landmarks = np.array([[60, 80], [140, 80], [180, 120], [70, 150], [130, 150]])
    report = checker.assess(img, box=[0, 0, 200, 200], detection_confidence=0.99, landmarks=landmarks)
    assert "extreme_pose" in report.reasons
