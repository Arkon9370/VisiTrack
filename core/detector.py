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
from typing import Any

from PIL import Image

from .config import settings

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
            wants_cuda = settings.device in ("auto", "cuda")
            device = torch.device("cuda" if wants_cuda and torch.cuda.is_available() else "cpu")
        self.device = device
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
        face_tensor = self.mtcnn(image)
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
        image = image.convert("RGB")
        boxes, probs = self.mtcnn.detect(image)
        face_tensor = self.mtcnn(image)
        return face_tensor, boxes, probs
