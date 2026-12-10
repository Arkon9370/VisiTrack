"""Read-only application resources and the default writable data directory."""

import os
import sys
from pathlib import Path


def resource_path(*parts: str) -> Path:
    root = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parents[1]))
    return root.joinpath(*parts)


def default_data_dir() -> Path:
    if not getattr(sys, "frozen", False):
        return resource_path("data")
    if sys.platform == "win32":
        local = os.getenv("LOCALAPPDATA")
        return (Path(local) if local else Path.home() / "AppData" / "Local") / "visitrack"
    return Path.home() / ".local" / "share" / "visitrack"
