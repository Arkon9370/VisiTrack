"""
core/quality.py
----------------
Face-quality gating for enrollment and recognition frames.

Deliberately has NO dependency on torch/facenet so it can run cheaply on
every captured frame (and be unit-tested without the ML stack installed).

Implements real, computed metrics:
  - blur         : variance of a Laplacian-like edge filter (higher = sharper)
  - brightness   : mean pixel intensity of the grayscale face crop
  - face_size    : detected-face bounding-box area vs. the full frame
  - confidence    : the detector's own confidence for the box (pass-through)
  - framing      : how much of the face is inside the frame, and whether a
                   second face of similar size makes the subject ambiguous

Pose (yaw/pitch/roll) estimation requires facial landmarks. MTCNN can supply
5-point landmarks; when they are not provided, `pose` is reported as `None`
and pose-based rejection is skipped rather than silently faked.

Thresholds are read from `core.config.settings` and are explicitly
documented as *heuristic defaults*, not values calibrated against a labeled
quality dataset for this deployment.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from PIL import Image

from .config import settings

# Share of the detected face box that must fall inside the frame.
MIN_VISIBLE_RATIO = 0.75


@dataclass
class PoseEstimate:
    yaw: float
    pitch: float
    roll: float


@dataclass
class QualityReport:
    face_detected: bool
    detection_confidence: float | None
    face_size_ratio: float | None
    blur_score: float | None
    brightness: float | None
    pose: PoseEstimate | None
    quality_passed: bool
    reasons: list[str]

    def to_dict(self) -> dict:
        d = asdict(self)
        return d


def _laplacian_variance(gray: np.ndarray) -> float:
    """
    Sharpness metric: variance of a discrete Laplacian.
    Low variance ⇒ few sharp edges ⇒ likely blurry.
    Implemented with plain numpy convolution to avoid an OpenCV dependency.
    """
    kernel = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=np.float32)
    gray = gray.astype(np.float32)
    # 'valid' 2D convolution via simple padding + stride tricks (small images,
    # so a direct approach is fine — no need for scipy).
    padded = np.pad(gray, 1, mode="edge")
    out = np.zeros_like(gray)
    h, w = gray.shape
    for dy in range(3):
        for dx in range(3):
            weight = kernel[dy, dx]
            if weight == 0:
                continue
            out += weight * padded[dy : dy + h, dx : dx + w]
    return float(out.var())


def _to_grayscale_array(image: Image.Image) -> np.ndarray:
    return np.asarray(image.convert("L"), dtype=np.float32)


def estimate_pose_from_landmarks(landmarks: np.ndarray | None) -> PoseEstimate | None:
    """
    Very approximate yaw/roll estimate from 5-point MTCNN landmarks
    (left_eye, right_eye, nose, mouth_left, mouth_right).

    This is a coarse geometric heuristic (eye-line tilt for roll, nose
    offset from the eye midpoint for yaw), NOT a learned head-pose model.
    Pitch cannot be reasonably estimated from 5 points and is always 0.0.
    Treat this as a cheap sanity filter, not a precise pose regressor.
    """
    if landmarks is None:
        return None
    landmarks = np.asarray(landmarks)
    if landmarks.shape[0] < 3:
        return None

    left_eye, right_eye, nose = landmarks[0], landmarks[1], landmarks[2]
    eye_mid = (left_eye + right_eye) / 2.0
    eye_dist = float(np.linalg.norm(right_eye - left_eye)) or 1.0

    # Roll: angle of the eye line vs horizontal.
    dy = right_eye[1] - left_eye[1]
    dx = right_eye[0] - left_eye[0]
    roll = float(np.degrees(np.arctan2(dy, dx)))

    # Yaw: horizontal offset of the nose from the eye midpoint, normalised
    # by inter-eye distance, mapped to a rough degree scale.
    # A point moving left in the camera frame is moving to the subject's right.
    yaw = float((eye_mid[0] - nose[0]) / eye_dist * 90.0)

    return PoseEstimate(yaw=yaw, pitch=0.0, roll=roll)


class FaceQualityChecker:
    """Stateless quality gate. Configure via `core.config.settings` or overrides."""

    def __init__(
        self,
        min_blur_score: float | None = None,
        min_brightness: float | None = None,
        max_brightness: float | None = None,
        min_face_size_ratio: float | None = None,
        max_abs_yaw: float | None = None,
        min_detection_confidence: float | None = None,
    ) -> None:
        self.min_blur_score = min_blur_score if min_blur_score is not None else settings.quality_min_blur_score
        self.min_brightness = min_brightness if min_brightness is not None else settings.quality_min_brightness
        self.max_brightness = max_brightness if max_brightness is not None else settings.quality_max_brightness
        self.min_face_size_ratio = (
            min_face_size_ratio if min_face_size_ratio is not None else settings.quality_min_face_size_ratio
        )
        self.max_abs_yaw = max_abs_yaw if max_abs_yaw is not None else settings.quality_max_abs_yaw
        self.min_detection_confidence = (
            min_detection_confidence
            if min_detection_confidence is not None
            else settings.detector_confidence_threshold
        )

    def assess(
        self,
        image: Image.Image,
        box: list | None = None,
        detection_confidence: float | None = None,
        landmarks: np.ndarray | None = None,
        visible_ratio: float | None = None,
        crowded: bool = False,
    ) -> QualityReport:
        reasons: list[str] = []

        if box is None:
            return QualityReport(
                face_detected=False,
                detection_confidence=detection_confidence,
                face_size_ratio=None,
                blur_score=None,
                brightness=None,
                pose=None,
                quality_passed=False,
                reasons=["no_face_detected"],
            )

        img_w, img_h = image.size
        x1, y1, x2, y2 = box
        face_w = max(0.0, x2 - x1)
        face_h = max(0.0, y2 - y1)
        face_area = face_w * face_h
        frame_area = float(img_w * img_h) or 1.0
        face_size_ratio = face_area / frame_area

        face_crop = image.crop((max(0, int(x1)), max(0, int(y1)), min(img_w, int(x2)), min(img_h, int(y2))))
        if face_crop.size[0] == 0 or face_crop.size[1] == 0:
            face_crop = image
        gray = _to_grayscale_array(face_crop)

        blur_score = _laplacian_variance(gray)
        brightness = float(gray.mean())
        pose = estimate_pose_from_landmarks(landmarks)

        if detection_confidence is not None and detection_confidence < self.min_detection_confidence:
            reasons.append("low_detection_confidence")
        if blur_score < self.min_blur_score:
            reasons.append("too_blurry")
        if brightness < self.min_brightness:
            reasons.append("too_dark")
        if brightness > self.max_brightness:
            reasons.append("overexposed")
        if face_size_ratio < self.min_face_size_ratio:
            reasons.append("face_too_small")
        if visible_ratio is not None and visible_ratio < MIN_VISIBLE_RATIO:
            reasons.append("face_cut_off")
        if crowded:
            reasons.append("multiple_faces")
        if pose is not None and abs(pose.yaw) > self.max_abs_yaw:
            reasons.append("extreme_pose")

        return QualityReport(
            face_detected=True,
            detection_confidence=detection_confidence,
            face_size_ratio=face_size_ratio,
            blur_score=blur_score,
            brightness=brightness,
            pose=pose,
            quality_passed=len(reasons) == 0,
            reasons=reasons,
        )
