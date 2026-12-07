"""
core/embedder.py
-----------------
Generates 512-dimensional L2-normalised face embeddings using a FaceNet
InceptionResnetV1 backbone pre-trained on VGGFace2 (or a fine-tuned /
ArcFace-trained checkpoint — see training/).
"""

from __future__ import annotations

import abc
import hashlib
import logging
from collections.abc import Callable
from pathlib import Path
from urllib.request import urlopen

from PIL import Image

from .config import settings
from .detector import BaseFaceDetector, FaceDetector
from .device import device_name

logger = logging.getLogger(__name__)


BASELINE_SHA256 = "281cebca8662831adb987a874bdcb36e73f5b1c6dc5ee5878f305e985625d99b"
BASELINE_FILENAME = "20180402-114759-vggface2.pt"
BASELINE_SOURCE = (
    "https://github.com/timesler/facenet-pytorch/releases/download/v2.2.9/"
    + BASELINE_FILENAME
)


def weights_file() -> Path:
    return settings.data_dir / "models" / BASELINE_FILENAME


def verify_weights(path: Path) -> bool:
    with path.open("rb") as handle:
        digest = hashlib.sha256()
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest() == BASELINE_SHA256


def prepare_weights(emit: Callable[[dict], None]) -> dict:
    if settings.mock_ml:
        return {"ready": True, "mock": True}
    target = weights_file()
    if target.is_file() and verify_weights(target):
        return {"ready": True, "size": target.stat().st_size}
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_suffix(".partial")
    amount = 0
    try:
        with urlopen(BASELINE_SOURCE, timeout=20) as response, partial.open("wb") as handle:
            length = int(response.headers.get("Content-Length", "0"))
            while chunk := response.read(1024 * 1024):
                handle.write(chunk)
                amount += len(chunk)
                emit({"event": "download", "downloaded_bytes": amount, "total_bytes": length,
                      "progress": amount / length if length else 0})
        if not amount or (length and length != amount):
            raise OSError("The weight download was incomplete. Retry or install the file offline.")
        if not verify_weights(partial):
            raise OSError("The baseline download does not match the expected SHA-256 digest.")
        partial.replace(target)
    finally:
        partial.unlink(missing_ok=True)
    return {"ready": True, "size": amount}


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
            device = torch.device(device_name(torch))
        self.device = device

        weights_path = weights_path or weights_file()
        if not weights_path.is_file():
            raise FileNotFoundError("Prepare the baseline model from System or install the official weights offline.")
        if weights_path == weights_file() and not verify_weights(weights_path):
            raise OSError("The local baseline weights do not match the expected SHA-256 digest.")
        self.model = InceptionResnetV1(pretrained=None).to(self.device)
        self.loaded_weights_path: str | None = None
        if weights_path:
            state = torch.load(weights_path, map_location=self.device, weights_only=True)
            self.model.load_state_dict({key: value for key, value in state.items() if not key.startswith("logits.")})
            self.loaded_weights_path = str(weights_path)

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
