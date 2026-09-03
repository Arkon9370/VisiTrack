"""
core/embedder.py
-----------------
Generates 512-dimensional L2-normalised face embeddings using a FaceNet
InceptionResnetV1 backbone pre-trained on VGGFace2 (or a fine-tuned /
ArcFace-trained checkpoint — see training/).
"""

from __future__ import annotations

import abc
import logging
from pathlib import Path

from PIL import Image

from .config import settings
from .detector import BaseFaceDetector, FaceDetector

logger = logging.getLogger(__name__)


class BaseFaceEmbedder(abc.ABC):
    """Interface every embedding backend must implement."""

    EMBEDDING_DIM: int = 512

    @abc.abstractmethod
    def embed_image(self, image: Image.Image):
        ...


class FaceEmbedder(BaseFaceEmbedder):
    """
    Converts face images into compact embedding vectors.

    Parameters
    ----------
    weights_path : Path | None
        Optional path to fine-tuned/ArcFace-trained ``.pth`` weights.
        Falls back to ``settings.model_path`` and, if that is unset, to the
        off-the-shelf VGGFace2 pretrained weights.
    device : torch.device | None
        Inference device; defaults to ``settings.device`` resolution.
    detector : BaseFaceDetector | None
        Injected detector (defaults to a new `FaceDetector`). Passing one in
        lets callers share a single detector instance across embedder calls.
    """

    EMBEDDING_DIM = 512

    def __init__(
        self,
        weights_path: Path | None = None,
        device=None,
        detector: BaseFaceDetector | None = None,
    ) -> None:
        try:
            import torch
            import torch.nn.functional as F
            from facenet_pytorch import InceptionResnetV1
        except ImportError as exc:  # pragma: no cover
            raise ImportError(
                "FaceEmbedder requires 'torch' and 'facenet-pytorch'. "
                "Install ML extras: pip install -r requirements-ml.txt"
            ) from exc

        self._F = F
        self._torch = torch

        if device is None:
            wants_cuda = settings.device in ("auto", "cuda")
            device = torch.device("cuda" if wants_cuda and torch.cuda.is_available() else "cpu")
        self.device = device

        self.model = InceptionResnetV1(pretrained="vggface2").to(self.device)

        weights_path = weights_path or (Path(settings.model_path) if settings.model_path else None)
        self.loaded_weights_path: str | None = None
        if weights_path and Path(weights_path).exists():
            state = torch.load(weights_path, map_location=self.device)
            self.model.load_state_dict(state)
            self.loaded_weights_path = str(weights_path)
            logger.info("Loaded fine-tuned weights from %s", weights_path)
        else:
            logger.info("Using off-the-shelf VGGFace2-pretrained weights (no fine-tuned checkpoint found)")

        self.model.eval()
        self.detector = detector or FaceDetector(device=self.device)

    @property
    def model_version(self) -> str:
        return settings.model_version

    def embed_tensor(self, face_tensor):
        """Compute an embedding from an already-cropped/aligned face tensor."""
        torch = self._torch
        F = self._F
        with torch.no_grad():
            if face_tensor.ndim == 3:
                face_tensor = face_tensor.unsqueeze(0)
            face_tensor = face_tensor.to(self.device)
            embedding = self.model(face_tensor)
            embedding = F.normalize(embedding, p=2, dim=1)
            return embedding.squeeze(0).cpu()

    def embed_image(self, image: Image.Image):
        """Detect the primary face in *image* and return its embedding, or None."""
        face_tensor = self.detector.detect(image)
        if face_tensor is None:
            return None
        return self.embed_tensor(face_tensor)

    def embed_images(self, images: list) -> list:
        return [self.embed_image(img) for img in images]

    @staticmethod
    def cosine_similarity(a, b) -> float:
        import torch.nn.functional as F

        return float(F.cosine_similarity(a.unsqueeze(0), b.unsqueeze(0)).item())

    @staticmethod
    def euclidean_distance(a, b) -> float:
        import torch

        return float(torch.dist(a, b).item())
