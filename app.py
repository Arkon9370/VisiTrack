"""
visitrack/app.py
----------------
VisiTrack — Browser-based attendance system powered by face recognition.

Run:
    python app.py

Then open http://localhost:7860 in your browser.
"""

from __future__ import annotations

import logging
from pathlib import Path

import gradio as gr
import numpy as np
import torch
from PIL import Image

from core.auth import AuthManager
from core.database import UserDatabase
from core.embedder import FaceEmbedder

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Shared singletons  (instantiated once at startup)
# ---------------------------------------------------------------------------
_FINETUNED_WEIGHTS = Path("data/facenet_finetuned.pth")
embedder = FaceEmbedder(
    weights_path=_FINETUNED_WEIGHTS if _FINETUNED_WEIGHTS.exists() else None
)
db = UserDatabase()
auth = AuthManager(embedder=embedder, db=db)

# ---------------------------------------------------------------------------
# Registration: guided multi-shot capture
# ---------------------------------------------------------------------------

# Instructions shown to the user before each capture step.
# The system collects one photo per step → up to 7 photos total.
CAPTURE_STEPS: list[dict] = [
    {
        "step": 1,
        "instruction": "📸 Step 1 / 7 — Look straight at the camera.\n"
                       "Make sure your face is well-lit from the front.",
    },
    {
        "step": 2,
        "instruction": "📸 Step 2 / 7 — Turn your head slightly to the LEFT.\n"
                       "Keep your eyes visible.",
    },
    {
        "step": 3,
        "instruction": "📸 Step 3 / 7 — Turn your head slightly to the RIGHT.",
    },
    {
        "step": 4,
        "instruction": "📸 Step 4 / 7 — Tilt your head slightly UPWARD.",
    },
    {
        "step": 5,
        "instruction": "📸 Step 5 / 7 — Tilt your head slightly DOWNWARD.",
    },
    {
        "step": 6,
        "instruction": "📸 Step 6 / 7 — If you wear glasses, REMOVE them\n"
                       "and look straight at the camera.",
    },
    {
        "step": 7,
        "instruction": "📸 Step 7 / 7 — Final shot.\n"
                       "Stand in different lighting if possible (e.g., side-lit).",
    },
]


def _pil_from_gradio(img) -> Image.Image | None:
    """Convert a Gradio webcam output (numpy array or PIL) to PIL RGB."""
    if img is None:
        return None
    if isinstance(img, np.ndarray):
        return Image.fromarray(img.astype(np.uint8)).convert("RGB")
    if isinstance(img, Image.Image):
        return img.convert("RGB")
    return None


# ---------------------------------------------------------------------------
# State class (per-session)
# ---------------------------------------------------------------------------

class RegistrationState:
    def __init__(self):
        self.reset()

    def reset(self):
        self.images: list[Image.Image] = []
        self.embeddings: list[torch.Tensor] = []
        self.current_step: int = 0
        self.display_name: str = ""

    @property
    def done(self) -> bool:
        return self.current_step >= len(CAPTURE_STEPS)

    @property
    def next_instruction(self) -> str:
        if self.done:
            return "✅ All photos captured! Click **Register** to finish."
        return CAPTURE_STEPS[self.current_step]["instruction"]

    @property
    def progress(self) -> str:
        return f"Photos captured: {self.current_step} / {len(CAPTURE_STEPS)}"


# We use a module-level dict keyed by a Gradio session state object to
# store per-session registration progress.
_reg_sessions: dict[int, RegistrationState] = {}


def _get_state(session_id: int) -> RegistrationState:
    if session_id not in _reg_sessions:
        _reg_sessions[session_id] = RegistrationState()
    return _reg_sessions[session_id]


# ---------------------------------------------------------------------------
# Gradio handler functions
# ---------------------------------------------------------------------------

# ---- Registration ----------------------------------------------------------

def reg_start(name: str, session_id: int):
    """Begin a new registration session for *name*."""
    name = name.strip()
    if not name:
        return (
            gr.update(value="⚠️ Please enter your full name first."),
            gr.update(value=""),
            gr.update(visible=False),
        )

    state = _get_state(session_id)
    state.reset()
    state.display_name = name

    return (
        gr.update(value=f"👋 Hi **{name}**! Follow the on-screen instructions."),
        gr.update(value=state.next_instruction),
        gr.update(visible=True),    # show capture panel
    )


def reg_capture(webcam_img, session_id: int):
    """Capture one frame and advance the step counter."""
    state = _get_state(session_id)

    if state.done:
        return (
            gr.update(value="✅ Already captured all photos. Click **Register**."),
            gr.update(value=state.progress),
        )

    pil = _pil_from_gradio(webcam_img)
    if pil is None:
        return (
            gr.update(value="⚠️ No image received. Please allow camera access."),
            gr.update(value=state.progress),
        )

    emb = embedder.embed_image(pil)
    if emb is None:
        return (
            gr.update(
                value="😕 No face detected in that photo.\n"
                      "Please adjust your position and try again."
            ),
            gr.update(value=state.progress),
        )

    state.images.append(pil)
    state.embeddings.append(emb)
    state.current_step += 1

    if state.done:
        msg = "✅ All photos captured! Click **Register** to finish."
    else:
        msg = CAPTURE_STEPS[state.current_step]["instruction"]

    return (
        gr.update(value=msg),
        gr.update(value=state.progress),
    )


def reg_finish(session_id: int):
    """Finalise registration: save images and embeddings to disk."""
    state = _get_state(session_id)

    if not state.images:
        return gr.update(value="⚠️ No images captured. Please restart registration.")

    if len(state.images) < 3:
        return gr.update(
            value=f"⚠️ Only {len(state.images)} photos captured. "
                  "Please capture at least 3 for reliable recognition."
        )

    # Capture everything the success message needs BEFORE resetting state.
    # (Previously `state.reset()` ran first, which zeroed `display_name` and
    # `images`, so the success message always fell back to the raw user_id
    # and always reported "saved" instead of the real photo count.)
    display_name = state.display_name
    photo_count = len(state.images)

    try:
        user_id = db.register_user(
            display_name=state.display_name,
            images=state.images,
            embeddings=state.embeddings,
        )
        state.reset()
        return gr.update(
            value=f"🎉 **{display_name or user_id}** registered successfully!\n\n"
                  f"User ID: `{user_id}`\n"
                  f"Photos stored: {photo_count}"
        )
    except ValueError as exc:
        return gr.update(value=f"❌ Registration failed: {exc}")
    except Exception as exc:
        logger.exception("Unexpected error during registration")
        return gr.update(value=f"❌ Unexpected error: {exc}")


# ---- Login -----------------------------------------------------------------

def handle_login(webcam_img):
    pil = _pil_from_gradio(webcam_img)
    if pil is None:
        return (
            gr.update(value="⚠️ No image captured. Please allow camera access."),
            gr.update(value=""),
        )

    result = auth.login(pil)
    if result.success:
        sim_pct = f"{result.similarity * 100:.1f}%"
        msg = (
            f"✅ **Login successful!**\n\n"
            f"Welcome, **{result.display_name}**\n"
            f"Confidence: {sim_pct}\n"
            f"Time: {result.timestamp.strftime('%H:%M:%S')}"
        )
        status = f"🟢 Logged in: {result.display_name}"
    else:
        msg = f"❌ **Login failed**\n\n{result.message}"
        status = "🔴 Not logged in"

    return gr.update(value=msg), gr.update(value=status)


# ---- Logout ----------------------------------------------------------------

def handle_logout(webcam_img):
    pil = _pil_from_gradio(webcam_img)
    if pil is None:
        return (
            gr.update(value="⚠️ No image captured. Please allow camera access."),
            gr.update(value=""),
        )

    result = auth.logout(pil)
    if result.success:
        msg = (
            f"👋 **Logout successful!**\n\n"
            f"Goodbye, **{result.display_name}**\n"
            f"Time: {result.timestamp.strftime('%H:%M:%S')}"
        )
        status = "⚫ Logged out"
    else:
        msg = f"❌ **Logout failed**\n\n{result.message}"
        status = "🔴 Session not found"

    return gr.update(value=msg), gr.update(value=status)


# ---- Attendance log --------------------------------------------------------

def get_today_attendance():
    rows = auth.get_today_log()
    if not rows:
        return "No attendance records for today yet."
    lines = ["| Time | Name | Event |", "|------|------|-------|"]
    for row in rows:
        lines.append(
            f"| {row['time']} | {row['display_name']} | {row['event']} |"
        )
    return "\n".join(lines)


def get_registered_users():
    users = db.list_users()
    if not users:
        return "No users registered yet."
    lines = ["| Name | User ID | Registered | Photos |", "|------|---------|------------|--------|"]
    for u in users:
        lines.append(
            f"| {u['display_name']} | `{u['user_id']}` | "
            f"{u['registered_at'][:10]} | {u['image_count']} |"
        )
    return "\n".join(lines)


def get_active_sessions():
    sessions = auth.get_active_sessions()
    if not sessions:
        return "No active sessions."
    lines = ["| Name | Logged in at |", "|------|-------------|"]
    for s in sessions:
        lines.append(f"| {s['display_name']} | {s['login_time']} |")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Build the Gradio UI
# ---------------------------------------------------------------------------

ACCENT = "#4F46E5"   # indigo

custom_css = """
body { font-family: 'Inter', sans-serif; }
.gr-button-primary { background: #4F46E5 !important; border-color: #4F46E5 !important; }
.title-block { text-align: center; padding: 1rem 0; }
.status-box textarea { font-weight: 600; font-size: 1rem; }
"""


def build_ui() -> gr.Blocks:
    with gr.Blocks(
        title="VisiTrack — Face Recognition Attendance",
        css=custom_css,
        theme=gr.themes.Soft(primary_hue="indigo"),
    ) as demo:

        # ----------------------------------------------------------------
        # Header
        # ----------------------------------------------------------------
        gr.HTML(
            """
            <div class="title-block">
              <h1 style="font-size:2rem;font-weight:700;color:#4F46E5;">
                🎯 VisiTrack
              </h1>
              <p style="color:#6B7280;font-size:1rem;">
                Intelligent Face Recognition Attendance System
              </p>
            </div>
            """
        )

        # Session ID (Gradio State) – uniquely identifies this browser tab
        session_id = gr.State(value=id(object()))

        # ================================================================
        # TAB 1: Register
        # ================================================================
        with gr.Tab("📝 Register"):
            gr.Markdown(
                "### Register a new user\n"
                "Enter your full name, then follow the guided photo capture process. "
                "The system takes **7 photos** from different angles to build a robust profile."
            )

            with gr.Row():
                with gr.Column(scale=1):
                    reg_name = gr.Textbox(
                        label="Full Name",
                        placeholder="e.g. Arjun Sharma",
                        max_lines=1,
                    )
                    btn_start_reg = gr.Button(
                        "▶  Start Registration", variant="primary"
                    )
                    reg_status_msg = gr.Markdown("")

                with gr.Column(scale=2, visible=False) as reg_capture_panel:
                    reg_instruction = gr.Markdown("", label="Instruction")
                    reg_webcam = gr.Image(
                        sources=["webcam"],
                        type="numpy",
                        label="📷 Webcam Feed",
                        streaming=False,
                        mirror_webcam=True,
                    )
                    reg_progress = gr.Textbox(
                        label="Progress",
                        value="Photos captured: 0 / 7",
                        interactive=False,
                    )
                    with gr.Row():
                        btn_capture = gr.Button("📸 Capture Photo", variant="secondary")
                        btn_register = gr.Button("✅ Register", variant="primary")
                    reg_result = gr.Markdown("")

            # Wire up events
            btn_start_reg.click(
                fn=reg_start,
                inputs=[reg_name, session_id],
                outputs=[reg_status_msg, reg_instruction, reg_capture_panel],
            )
            btn_capture.click(
                fn=reg_capture,
                inputs=[reg_webcam, session_id],
                outputs=[reg_instruction, reg_progress],
            )
            btn_register.click(
                fn=reg_finish,
                inputs=[session_id],
                outputs=[reg_result],
            )

        # ================================================================
        # TAB 2: Login
        # ================================================================
        with gr.Tab("🔐 Login"):
            gr.Markdown(
                "### Login with your face\n"
                "Look at the camera and click **Login**. "
                "Your attendance will be recorded automatically."
            )
            with gr.Row():
                with gr.Column():
                    login_webcam = gr.Image(
                        sources=["webcam"],
                        type="numpy",
                        label="📷 Webcam",
                        streaming=False,
                        mirror_webcam=True,
                    )
                    btn_login = gr.Button("🔐 Login", variant="primary")

                with gr.Column():
                    login_result = gr.Markdown("Waiting for login…")
                    login_status = gr.Textbox(
                        label="Session Status",
                        interactive=False,
                        elem_classes=["status-box"],
                    )

            btn_login.click(
                fn=handle_login,
                inputs=[login_webcam],
                outputs=[login_result, login_status],
            )

        # ================================================================
        # TAB 3: Logout
        # ================================================================
        with gr.Tab("🚪 Logout"):
            gr.Markdown(
                "### Logout\n"
                "Look at the camera and click **Logout** to end your session."
            )
            with gr.Row():
                with gr.Column():
                    logout_webcam = gr.Image(
                        sources=["webcam"],
                        type="numpy",
                        label="📷 Webcam",
                        streaming=False,
                        mirror_webcam=True,
                    )
                    btn_logout = gr.Button("🚪 Logout", variant="stop")

                with gr.Column():
                    logout_result = gr.Markdown("Waiting for logout…")
                    logout_status = gr.Textbox(
                        label="Session Status",
                        interactive=False,
                        elem_classes=["status-box"],
                    )

            btn_logout.click(
                fn=handle_logout,
                inputs=[logout_webcam],
                outputs=[logout_result, logout_status],
            )

        # ================================================================
        # TAB 4: Dashboard
        # ================================================================
        with gr.Tab("📊 Dashboard"):
            gr.Markdown("### Live Dashboard")

            with gr.Row():
                btn_refresh = gr.Button("🔄 Refresh", variant="secondary")

            with gr.Row():
                with gr.Column():
                    gr.Markdown("#### 🟢 Active Sessions")
                    active_sessions_box = gr.Markdown("")

                with gr.Column():
                    gr.Markdown("#### 📋 Today's Attendance")
                    attendance_box = gr.Markdown("")

            gr.Markdown("#### 👥 Registered Users")
            users_box = gr.Markdown("")

            def refresh_dashboard():
                return (
                    gr.update(value=get_active_sessions()),
                    gr.update(value=get_today_attendance()),
                    gr.update(value=get_registered_users()),
                )

            btn_refresh.click(
                fn=refresh_dashboard,
                outputs=[active_sessions_box, attendance_box, users_box],
            )

            # Load on tab select
            demo.load(
                fn=refresh_dashboard,
                outputs=[active_sessions_box, attendance_box, users_box],
            )

    return demo


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    """
    Entry point used by the `visitrack` console script (see setup.py).
    Previously setup.py declared `visitrack=app:main` but no `main()`
    existed, so `pip install -e .` produced a broken console script.
    """
    ui = build_ui()
    ui.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,        # Set True to get a public Gradio link
        show_error=True,
        favicon_path=None,
    )


if __name__ == "__main__":
    main()
