from typing import Any

from .config import settings


def device_name(torch: Any) -> str:
    if settings.device in ("auto", "cuda") and torch.cuda.is_available():
        return "cuda"
    if settings.device in ("auto", "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"
