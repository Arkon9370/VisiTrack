"""
visitrack/core/auth.py
----------------------
Login / logout business logic with face verification and CSV attendance logging.
"""

from __future__ import annotations

import csv
import logging
from dataclasses import dataclass, field
from datetime import datetime

from PIL import Image

from .config import settings
from .database import UserDatabase
from .embedder import FaceEmbedder

logger = logging.getLogger(__name__)

ATTENDANCE_DIR = settings.data_dir / "attendance_logs"
ATTENDANCE_DIR.mkdir(parents=True, exist_ok=True)

# Cosine-similarity threshold: faces with similarity >= this are accepted.
# Sourced from core.config.settings (FACE_MATCH_THRESHOLD env var).
# NOTE: 0.72 is the value inherited from the original project and has not
# been experimentally calibrated for this deployment — see
# evaluation/calibration.py and README "Evaluation Methodology".
DEFAULT_THRESHOLD: float = settings.face_match_threshold


@dataclass
class AuthResult:
    """Outcome of a face authentication attempt."""
    success: bool
    user_id: str | None = None
    display_name: str | None = None
    similarity: float = 0.0
    message: str = ""
    timestamp: datetime = field(default_factory=datetime.now)


class AuthManager:
    """
    Handles face-based authentication and attendance recording.

    Parameters
    ----------
    embedder : FaceEmbedder
        Shared embedder instance (reused across sign-in attempts).
    db : UserDatabase
        Shared database instance.
    threshold : float
        Minimum cosine similarity to accept a login.
    """

    def __init__(
        self,
        embedder: FaceEmbedder,
        db: UserDatabase,
        threshold: float = DEFAULT_THRESHOLD,
    ) -> None:
        self.embedder = embedder
        self.db = db
        self.threshold = threshold
        # Track current login state  {user_id -> login_datetime}
        self._active_sessions: dict[str, datetime] = {}

    # ------------------------------------------------------------------
    # Core verification
    # ------------------------------------------------------------------

    def verify(self, image: Image.Image) -> AuthResult:
        """
        Match *image* against all registered embeddings.

        Returns
        -------
        AuthResult
            Contains ``success``, ``user_id``, ``display_name``, and
            ``similarity`` among other fields.
        """
        live_emb = self.embedder.embed_image(image)
        if live_emb is None:
            return AuthResult(
                success=False,
                message="No face detected. Please look directly at the camera.",
            )

        user_ids, known_embs = self.db.load_all_embeddings()
        if not user_ids:
            return AuthResult(
                success=False,
                message="No registered users found. Please register first.",
            )

        import torch.nn.functional as F  # lazy import: verify() is only reachable once an embedder exists

        # Cosine similarity against all known embeddings
        sims = F.cosine_similarity(
            live_emb.unsqueeze(0), known_embs
        )                                           # (N,)
        best_idx = int(sims.argmax())
        best_sim = float(sims[best_idx])
        best_uid = user_ids[best_idx]

        if best_sim >= self.threshold:
            meta = self.db.get_user(best_uid)
            return AuthResult(
                success=True,
                user_id=best_uid,
                display_name=meta["display_name"] if meta else best_uid,
                similarity=best_sim,
                message=f"Welcome back, {meta['display_name']}!",
            )

        return AuthResult(
            success=False,
            similarity=best_sim,
            message=(
                f"Face not recognised (best similarity: {best_sim:.2f}, "
                f"threshold: {self.threshold:.2f}). "
                "Please re-try or register."
            ),
        )

    # ------------------------------------------------------------------
    # Login / Logout
    # ------------------------------------------------------------------

    def login(self, image: Image.Image) -> AuthResult:
        """
        Authenticate *image* and record a LOGIN event if successful.

        If the user is already logged in their previous session is closed
        first (e.g. they forgot to log out).
        """
        result = self.verify(image)
        if result.success:
            uid = result.user_id
            if uid in self._active_sessions:
                # Auto-logout the stale session
                logger.info(
                    "Auto-closing stale session for '%s' before re-login.", uid
                )
                self._log_attendance(uid, result.display_name, "AUTO_LOGOUT")
                del self._active_sessions[uid]

            self._active_sessions[uid] = result.timestamp
            self._log_attendance(uid, result.display_name, "LOGIN")
        return result

    def logout(self, image: Image.Image) -> AuthResult:
        """
        Authenticate *image* and record a LOGOUT event if successful.

        Returns a failure AuthResult if the user was not logged in.
        """
        result = self.verify(image)
        if result.success:
            uid = result.user_id
            if uid not in self._active_sessions:
                result.success = False
                result.message = (
                    f"{result.display_name} was not logged in. "
                    "Please login first."
                )
                return result
            del self._active_sessions[uid]
            self._log_attendance(uid, result.display_name, "LOGOUT")
        return result

    def get_active_sessions(self) -> list[dict]:
        """Return a list of currently logged-in user metadata."""
        users = []
        for uid, login_time in self._active_sessions.items():
            meta = self.db.get_user(uid)
            if meta:
                users.append(
                    {
                        **meta,
                        "login_time": login_time.isoformat(timespec="seconds"),
                    }
                )
        return users

    # ------------------------------------------------------------------
    # Attendance logging
    # ------------------------------------------------------------------

    def _log_attendance(
        self,
        user_id: str,
        display_name: str | None,
        event: str,
    ) -> None:
        """Append one row to today's attendance CSV."""
        today = datetime.now().strftime("%Y-%m-%d")
        csv_path = ATTENDANCE_DIR / f"{today}.csv"
        write_header = not csv_path.exists()

        with csv_path.open("a", newline="") as fh:
            writer = csv.writer(fh)
            if write_header:
                writer.writerow(
                    ["date", "time", "user_id", "display_name", "event"]
                )
            now = datetime.now()
            writer.writerow(
                [
                    now.strftime("%Y-%m-%d"),
                    now.strftime("%H:%M:%S"),
                    user_id,
                    display_name or user_id,
                    event,
                ]
            )
        logger.info("[%s] %s → %s", event, display_name, today)

    def get_today_log(self) -> list[dict]:
        """Return today's attendance records as a list of dicts."""
        today = datetime.now().strftime("%Y-%m-%d")
        csv_path = ATTENDANCE_DIR / f"{today}.csv"
        if not csv_path.exists():
            return []
        with csv_path.open() as fh:
            reader = csv.DictReader(fh)
            return list(reader)
