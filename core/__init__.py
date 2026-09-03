# VisiTrack core package -- UI-agnostic face-recognition + attendance logic.
#
# Submodules:
#   config      settings resolved from environment variables
#   detector    face detection (MTCNN wrapper + interface)
#   embedder    face embedding (FaceNet/InceptionResnetV1 wrapper + interface)
#   quality     blur/brightness/size/pose quality gating (no torch required)
#   matcher     1:N vector search abstraction (brute-force / FAISS)
#   liveness    challenge-response anti-spoofing
#   database    legacy JSON-file user store (used by the Gradio demo app)
#   auth        login/logout + CSV attendance logging (Gradio demo app)
#   trainer     baseline fine-tuning script (cross-entropy)
#
# Heavy ML dependencies (torch, facenet-pytorch) are imported lazily inside
# detector.py/embedder.py so core.config and core.quality can be used
# without them installed (e.g. by the FastAPI backend's non-ML endpoints,
# or by unit tests).
from .config import settings  # noqa: F401
