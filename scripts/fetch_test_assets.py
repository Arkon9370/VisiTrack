"""Download the baseline weights and two public-domain NASA portraits for the real-model tests.

    python -m scripts.fetch_test_assets

Files go to data/test-assets (or VISITRACK_TEST_ASSETS), which Git ignores. Each
one is pinned by SHA-256.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
from urllib.request import Request, urlopen

from core.embedder import BASELINE_FILENAME, BASELINE_SHA256, BASELINE_SOURCE
from visitrack.resources import resource_path

COMMONS = "https://upload.wikimedia.org/wikipedia/commons/"
ASSETS = {
    BASELINE_FILENAME: (BASELINE_SOURCE, BASELINE_SHA256),
    "collins.jpg": (COMMONS + "8/88/Commander_Eileen_Collins_-_GPN-2000-001177.jpg",
                    "752846bd7bc6496b66ee4aebf1799635b676ba15b2c06adb6cf7be6da1eb91bb"),
    "chawla.jpg": (COMMONS + "9/9c/Kalpana_Chawla%2C_NASA_photo_portrait_in_orange_suit.jpg",
                   "1934e3673544a04adb45c6a97f5c179c64a7a7f50db033e841a1a1b4457d4303"),
}


def assets_dir() -> Path:
    return Path(os.getenv("VISITRACK_TEST_ASSETS", str(resource_path("data", "test-assets"))))


def digest(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest() if hasattr(hashlib, "file_digest") \
            else hashlib.sha256(handle.read()).hexdigest()


def main() -> None:
    root = assets_dir()
    root.mkdir(parents=True, exist_ok=True)
    for name, (url, expected) in ASSETS.items():
        target = root / name
        if target.is_file() and digest(target) == expected:
            print(f"{name}: ready")
            continue
        partial = target.with_suffix(".partial")
        with urlopen(Request(url, headers={"User-Agent": "visitrack-tests/1.0"}), timeout=60) as response:
            partial.write_bytes(response.read())
        if digest(partial) != expected:
            partial.unlink()
            raise SystemExit(f"{name}: the download does not match its expected SHA-256 digest")
        partial.replace(target)
        print(f"{name}: downloaded")


if __name__ == "__main__":
    main()
