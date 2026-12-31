"""
core/detector.py
-----------------
Face detection abstraction. `BaseFaceDetector` defines the interface so the
detection backend can be swapped (e.g. for a lighter model on edge devices)
without touching the rest of the pipeline. `FaceDetector` wraps MTCNN
(facenet-pytorch).

torch / facenet-pytorch are imported lazily inside __init__, not at module
import time, so this module (and anything that only needs the *interface*,
e.g. type checking or the FastAPI schema layer) can be imported in
environments without the ML extras installed.
"""

from __future__ import annotations

import abc
import logging
from math import atan2, degrees
from typing import Any, NamedTuple

import numpy as np
from PIL import Image

from .config import settings
from .device import device_name

logger = logging.getLogger(__name__)

# A second face at least this large (visible area, relative to the chosen face)
# makes it unclear who the frame belongs to.
CROWD_AREA_RATIO = 0.5
CROWD_CONFIDENCE = 0.9


class Detection(NamedTuple):
    """The face chosen from a frame, or all-empty when there is none."""

    crop: Any | None = None
    box: list[float] | None = None
    probability: float | None = None
    landmarks: np.ndarray | None = None
    visible_ratio: float | None = None
    crowded: bool = False


def visible_areas(boxes: np.ndarray, width: int, height: int) -> tuple[np.ndarray, np.ndarray]:
    """Return each box's area inside the frame, and that area as a share of the whole box."""
    sides = np.minimum(boxes[:, 2:4], (width, height)) - np.maximum(boxes[:, :2], 0)
    inside = np.prod(sides.clip(0), axis=1)
    full = np.prod((boxes[:, 2:4] - boxes[:, :2]).clip(1e-6), axis=1)
    return inside, inside / full


def primary_face(boxes: np.ndarray, width: int, height: int) -> int:
    """
    Pick the face the frame is about: large, inside the frame, and near its centre.

    MTCNN boxes can extend past the image. Ranking by raw box area let a
    half-visible bystander at the edge outrank the person in the middle.
    """
    inside, _ratio = visible_areas(boxes, width, height)
    offsets = (boxes[:, :2] + boxes[:, 2:4]) / 2 - (width / 2, height / 2)
    return int(np.argmax(inside - 2 * np.square(offsets).sum(axis=1)))


class BaseFaceDetector(abc.ABC):
    """Interface every face-detection backend must implement."""

    @abc.abstractmethod
    def detect(self, image: Image.Image) -> Any | None:
        """Return a normalised, aligned face tensor, or None if no face found."""

    @abc.abstractmethod
    def detect_with_box(self, image: Image.Image) -> tuple[Any | None, list | None, list | None]:
        """Return (face_tensor, boxes, probs) for downstream quality/pose checks."""


class FaceDetector(BaseFaceDetector):
    """
    Detects and crops the primary face from an image using MTCNN.

    Parameters
    ----------
    image_size : int | None
        Side length (px) of the square face crop fed to the embedder.
        Defaults to ``settings.face_image_size``.
    margin : int
        Pixel margin added around the detected face box.
    min_face_size : int | None
        Minimum face size (px) to detect. Defaults to ``settings.min_face_size``.
    device : torch.device | None
        Inference device; defaults to ``settings.device`` resolution.
    """

    def __init__(
        self,
        image_size: int | None = None,
        margin: int = 14,
        min_face_size: int | None = None,
        device=None,
    ) -> None:
        try:
            import torch
            from facenet_pytorch import MTCNN
        except ImportError as exc:  # pragma: no cover
            raise ImportError(
                "FaceDetector requires 'torch' and 'facenet-pytorch'. "
                "Install ML extras: pip install -r requirements-ml.txt"
            ) from exc

        image_size = image_size or settings.face_image_size
        min_face_size = min_face_size or settings.min_face_size

        if device is None:
            device = torch.device(device_name(torch))
        self.device = torch.device("cpu") if str(device) == "mps" else device
        if str(self.device) == "cpu":
            torch.set_num_threads(settings.cpu_threads)
        self.image_size = image_size

        self.mtcnn = MTCNN(
            image_size=image_size,
            margin=margin,
            min_face_size=min_face_size,
            thresholds=[0.6, 0.7, 0.7],
            factor=0.709,
            post_process=True,
            keep_all=False,  # `observe` chooses among the detected boxes
            device=self.device,
        )

    def detect(self, image: Image.Image):
        """
        Detect the primary face in *image* and return a normalised face tensor.

        Returns
        -------
        torch.Tensor | None
            Shape ``(3, image_size, image_size)`` float32 tensor, or *None* if
            no face was detected.
        """
        image = image.convert("RGB")
        face_tensor = self.observe(image).crop
        if face_tensor is None:
            logger.debug("No face detected in the provided image.")
        return face_tensor

    def detect_with_box(self, image: Image.Image):
        """
        Return the aligned face crop tensor plus raw bounding box(es) and
        detector confidence(s), needed for quality/pose assessment.

        Returns
        -------
        (tensor, boxes, probs)
            ``boxes`` is a list of ``[x1, y1, x2, y2]`` (or None), ``probs``
            is the matching list of detector confidences (or None).
        """
        face = self.observe(image)
        return face.crop, None if face.box is None else [face.box], None if face.probability is None else [face.probability]

    def observe(self, image: Image.Image) -> Detection:
        """Return the primary face with its crop, box, landmarks and framing details."""
        image = image.convert("RGB")
        boxes, probs, landmarks = self.mtcnn.detect(image, landmarks=True)
        if boxes is None:
            return Detection()
        boxes = np.asarray(boxes, dtype=np.float64)
        i = primary_face(boxes, *image.size)
        inside, ratios = visible_areas(boxes, *image.size)
        crowded = any(
            j != i and probs[j] >= CROWD_CONFIDENCE and inside[j] >= CROWD_AREA_RATIO * inside[i]
            for j in range(len(boxes))
        )
        x1, y1, x2, y2 = boxes[i]
        left_eye, right_eye = landmarks[i, :2]
        dx, dy = right_eye - left_eye
        roll = degrees(atan2(float(dy), float(dx)))
        if 2 < abs(roll) <= 35:
            image = image.rotate(
                roll, resample=Image.Resampling.BILINEAR, center=((x1 + x2) / 2, (y1 + y2) / 2),
            )
        crop = self.mtcnn.extract(image, boxes[i:i + 1], None)
        return Detection(crop, boxes[i].tolist(), float(probs[i]), landmarks[i], float(ratios[i]), crowded)
