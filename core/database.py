"""
visitrack/core/database.py
--------------------------
Manages persistent storage of registered users:
  - Face images saved as  data/registered_users/<NAME>_<serial>.png
  - Embeddings saved as   data/embeddings/<NAME>.pt   (stacked tensor)
  - User metadata in      data/users.json
"""

from __future__ import annotations

import json
import logging
import re
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING

from .config import settings

if TYPE_CHECKING:  # pragma: no cover
    import torch

logger = logging.getLogger(__name__)

# --------------------------------------------------------------------------
# Paths (driven by VISITRACK_DATA_DIR; defaults next to the package so it
# stays location-agnostic out of the box)
# --------------------------------------------------------------------------
_PACKAGE_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = settings.data_dir
USERS_DIR = DATA_DIR / "registered_users"
EMBEDDINGS_DIR = DATA_DIR / "embeddings"
USERS_JSON = DATA_DIR / "users.json"

for _d in (USERS_DIR, EMBEDDINGS_DIR):
    _d.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------

def _slugify(name: str) -> str:
    """Convert a display name to a filesystem-safe slug."""
    slug = re.sub(r"[^\w\s-]", "", name.strip())
    slug = re.sub(r"[\s]+", "_", slug)
    return slug.upper()


def _load_users() -> dict:
    if USERS_JSON.exists():
        with USERS_JSON.open() as fh:
            return json.load(fh)
    return {}


def _save_users(users: dict) -> None:
    with USERS_JSON.open("w") as fh:
        json.dump(users, fh, indent=2, default=str)


# --------------------------------------------------------------------------
# Public API
# --------------------------------------------------------------------------

class UserDatabase:
    """
    Thread-safe (single-process) interface to the VisiTrack user store.

    Each *user* is identified by a unique **user_id** (slug of the display
    name) and carries the following metadata::

        {
          "display_name": "Arjun Sharma",
          "user_id": "ARJUN_SHARMA",
          "registered_at": "2024-01-01T10:00:00",
          "image_count": 7,
          "embedding_path": "data/embeddings/ARJUN_SHARMA.pt"
        }
    """

    # ------------------------------------------------------------------
    # Registration
    # ------------------------------------------------------------------

    def register_user(
        self,
        display_name: str,
        images: list,        # list[PIL.Image.Image]
        embeddings: list[torch.Tensor],
    ) -> str:
        """
        Persist a new user with their face images and averaged embedding.

        Parameters
        ----------
        display_name : str
            Human-readable name (e.g. ``"Arjun Sharma"``).
        images : list[PIL.Image.Image]
            Between 5 and 10 face photos captured during guided registration.
        embeddings : list[torch.Tensor]
            Corresponding 512-d embedding for each image.

        Returns
        -------
        str
            The ``user_id`` assigned to the new user.

        Raises
        ------
        ValueError
            If a user with the same name already exists.
        """
        import torch  # lazy import: only registration actually needs torch

        user_id = _slugify(display_name)
        users = _load_users()

        if user_id in users:
            raise ValueError(
                f"A user with the name '{display_name}' is already registered. "
                "Please use a unique name."
            )

        # Save images -------------------------------------------------
        user_img_dir = USERS_DIR / user_id
        user_img_dir.mkdir(parents=True, exist_ok=True)

        for serial, img in enumerate(images, start=1):
            img_path = user_img_dir / f"{user_id}_{serial:03d}.png"
            img.save(img_path, format="PNG")
            logger.debug("Saved image: %s", img_path)

        # Average embeddings and L2-normalise -------------------------
        stacked = torch.stack(embeddings)                   # (N, 512)
        mean_emb = stacked.mean(dim=0)
        mean_emb = mean_emb / mean_emb.norm()               # unit norm
        emb_path = EMBEDDINGS_DIR / f"{user_id}.pt"
        torch.save(mean_emb.cpu(), emb_path)

        # Persist metadata --------------------------------------------
        users[user_id] = {
            "display_name": display_name,
            "user_id": user_id,
            "registered_at": datetime.now().isoformat(timespec="seconds"),
            "image_count": len(images),
            "embedding_path": str(emb_path),
        }
        _save_users(users)
        logger.info("Registered user '%s' (%s images)", display_name, len(images))
        return user_id

    # ------------------------------------------------------------------
    # Retrieval
    # ------------------------------------------------------------------

    def get_user(self, user_id: str) -> dict | None:
        """Return metadata dict for *user_id*, or *None* if not found."""
        return _load_users().get(user_id)

    def list_users(self) -> list[dict]:
        """Return a list of all registered user metadata dicts."""
        return list(_load_users().values())

    def load_all_embeddings(self) -> tuple[list[str], torch.Tensor]:
        """
        Load all stored mean embeddings into memory.

        Returns
        -------
        (user_ids, embeddings_tensor)
            *user_ids* is a list of strings; *embeddings_tensor* is shape
            ``(N, 512)`` where N = number of registered users.
        """
        import torch  # lazy import: only needed when actually loading tensors

        users = _load_users()
        user_ids: list[str] = []
        embeddings: list[torch.Tensor] = []

        for uid, meta in users.items():
            emb_path = Path(meta["embedding_path"])
            if not emb_path.is_absolute():
                emb_path = _PACKAGE_ROOT / emb_path  # back-compat with old relative paths
            if emb_path.exists():
                emb = torch.load(emb_path, map_location="cpu")
                user_ids.append(uid)
                embeddings.append(emb)
            else:
                logger.warning("Embedding file missing for user '%s'", uid)

        if not embeddings:
            return [], torch.empty(0, 512)

        return user_ids, torch.stack(embeddings)

    def is_registered(self, user_id: str) -> bool:
        return user_id in _load_users()

    def delete_user(self, user_id: str) -> bool:
        """Remove a user and all associated files. Returns True on success."""
        users = _load_users()
        if user_id not in users:
            return False

        meta = users.pop(user_id)
        # Remove embedding
        emb_path = Path(meta["embedding_path"])
        if not emb_path.is_absolute():
            emb_path = _PACKAGE_ROOT / emb_path
        emb_path.unlink(missing_ok=True)
        # Remove images
        user_img_dir = USERS_DIR / user_id
        if user_img_dir.exists():
            for f in user_img_dir.iterdir():
                f.unlink()
            user_img_dir.rmdir()

        _save_users(users)
        logger.info("Deleted user '%s'", user_id)
        return True
