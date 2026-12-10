"""Offline smoke test shared by source and frozen executables."""

from __future__ import annotations

import json
import os
import re
import threading
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.error import URLError
from urllib.request import Request, urlopen


def run(device: str) -> None:
    with TemporaryDirectory(prefix="visitrack-selftest-") as directory:
        root = Path(directory)
        for setting in ("JWT_SECRET", "VISITRACK_ENCRYPTION_KEY", "VISITRACK_ENCRYPTION_KEY_FILE"):
            os.environ.pop(setting, None)
        os.environ.update(
            VISITRACK_DATA_DIR=str(root),
            DATABASE_URL=f"sqlite:///{(root / 'visitrack.db').as_posix()}",
            VISITRACK_ENV="production",
            VISITRACK_MOCK_ML="0",
            VISITRACK_ALLOWED_HOSTS="127.0.0.1",
            MODEL_PATH="",
            VISITRACK_MODELS_DIR=str(root / "models"),
            DEVICE=device,
        )
        _check(root)


def _check(root: Path) -> None:
    import torch
    import uvicorn
    from facenet_pytorch import InceptionResnetV1
    from PIL import Image
    from torchvision.ops import nms

    from backend.db import SessionLocal, engine
    from backend.main import app
    from backend.models import Job
    from backend.queue import TERMINAL, enqueue
    from core.detector import FaceDetector
    from core.device import device_name
    from visitrack.__main__ import bind_server

    torch.set_num_threads(1)
    active = device_name(torch)
    print(f"Self-test device: {active} (requested {os.environ['DEVICE']}; CUDA available: {torch.cuda.is_available()})", flush=True)
    detector = FaceDetector(device=torch.device("cpu"))
    if detector.detect(Image.new("RGB", (160, 160))) is not None:
        raise RuntimeError("The CPU detector returned a face for a blank frame.")
    with torch.inference_mode():
        if nms(torch.tensor([[0.0, 0.0, 1.0, 1.0]]), torch.tensor([1.0]), 0.5).tolist() != [0]:
            raise RuntimeError("The Torchvision native operators are unavailable.")
        vector = InceptionResnetV1(pretrained=None).eval()(torch.zeros((1, 3, 160, 160)))
        if vector.shape != (1, 512) or not torch.isfinite(vector).all():
            raise RuntimeError("The CPU embedding returned an invalid vector.")

    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=0, proxy_headers=False, log_level="warning"))
    with bind_server("127.0.0.1", 0) as listener:
        origin = f"http://127.0.0.1:{listener.getsockname()[1]}"
        thread = threading.Thread(target=server.run, kwargs={"sockets": [listener]}, daemon=True)
        thread.start()
        try:
            deadline = time.monotonic() + 45
            while thread.is_alive() and time.monotonic() < deadline:
                try:
                    with urlopen(f"{origin}/api/v1/health", timeout=1) as response:
                        health = json.load(response)
                    if health["status"] != "ok" or not health["ml_stack_available"]:
                        raise RuntimeError(f"Unexpected health response: {health}")
                    break
                except (URLError, TimeoutError):
                    time.sleep(0.1)
            else:
                raise RuntimeError("The local health endpoint did not respond.")
            with urlopen(origin, timeout=5) as response:
                page = response.read().decode()
            script = re.search(r'<script[^>]+src="(/assets/[^"]+\.js)"', page)
            if "VisiTrack" not in page or not script:
                raise RuntimeError("The compiled frontend is missing.")
            with urlopen(origin + script[1], timeout=5) as response:
                if not response.read(1):
                    raise RuntimeError("The compiled frontend asset is empty.")
            request = Request(f"{origin}/api/v1/auth/setup", method="POST",
                              data=b'{"username":"smoke","password":"temporary-smoke-only"}',
                              headers={"Content-Type": "application/json"})
            with urlopen(request, timeout=10) as response:
                if response.status != 201 or not json.load(response)["access_token"]:
                    raise RuntimeError("Administrator setup failed.")
            sample = root / "input" / "synthetic"
            sample.mkdir(parents=True)
            Image.new("RGB", (32, 32)).save(sample / "sample.png")
            with SessionLocal() as db:
                job_id = enqueue(db, "import", "Self-test worker", {
                    "source": "folder", "folder": str(sample.parent), "dataset": "0" * 32,
                    "notes": "Synthetic smoke fixture", "purpose": "training",
                }, "smoke").id
            deadline = time.monotonic() + 90
            while time.monotonic() < deadline:
                with SessionLocal() as db:
                    job = db.get(Job, job_id)
                    if job and job.status in TERMINAL:
                        if job.status != "succeeded":
                            raise RuntimeError(f"Bundled worker failed: {job.error}\n{Path(job.log_path).read_text(errors='replace')}")
                        break
                time.sleep(0.2)
            else:
                raise RuntimeError("The bundled worker did not finish.")
        finally:
            server.should_exit = True
            thread.join(timeout=15)
            engine.dispose()
    print("Self-test passed: HTTP, frontend, SQLite, admin setup, worker and CPU inference.", flush=True)
