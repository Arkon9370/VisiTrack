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
from typing import Any

from PIL import Image

from .config import settings
from .device import device_name

logger = logging.getLogger(__name__)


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
    Detects and crops the single dominant face from an image using MTCNN.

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
            keep_all=False,  # Only keep the largest / most-confident face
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
        face_tensor, _box, _prob, _landmarks = self.observe(image)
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

        Notes
        -----
        The previous implementation discarded the detector's confidence
        score (it unpacked a call to `return_prob=True` and immediately
        threw the probability away, then re-ran `.detect()` without ever
        surfacing it). This version keeps the confidence, which the quality
        gate needs.
        """
        face, box, probability, _landmarks = self.observe(image)
        return face, None if box is None else [box], None if probability is None else [probability]

    def observe(self, image: Image.Image):
        """Return the largest detected face, its crop, and five landmarks."""
        import numpy as np

        image = image.convert("RGB")
        boxes, probs, landmarks = self.mtcnn.detect(image, landmarks=True)
        if boxes is None:
            return None, None, None, None
        areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
        i = int(np.argmax(areas))
        x1, y1, x2, y2 = boxes[i]
        left_eye, right_eye = landmarks[i, :2]
        dx, dy = right_eye - left_eye
        roll = degrees(atan2(float(dy), float(dx)))
        if 2 < abs(roll) <= 35:
            image = image.rotate(
                roll, resample=Image.Resampling.BILINEAR, center=((x1 + x2) / 2, (y1 + y2) / 2),
            )
        crop = self.mtcnn.extract(image, boxes[i:i + 1], None)
        return crop, boxes[i].tolist(), float(probs[i]), landmarks[i]
