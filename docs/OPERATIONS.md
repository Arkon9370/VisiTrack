# Operations

This document covers installation, hardware setup, maintenance, and the scope of verified deployment results.

## Table of contents

1. [Install and launch](#install-and-launch)
2. [Setup and test variables](#setup-and-test-variables)
3. [Upgrade and backups](#upgrade-and-backups)
4. [Optional LAN and Docker](#optional-lan-and-docker)
5. [Verification](#verification)
6. [Related documents](#related-documents)

## Install and launch

After creating a Python 3.10–3.12 virtual environment, activate it and install from the repository root.

```bash
python -m pip install -r requirements.txt -e .
visitrack serve
```

For a smaller CPU-only Linux install, run the following in a fresh environment.

```bash
python -m pip install torch==2.2.2 torchvision==0.17.2 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt -e .
visitrack serve
```

The FaceNet package version pins Torch 2.2, Torchvision 0.17, NumPy below 2 and Pillow below 10.3. Check compatible wheels when changing Python or upgrading these packages. On NVIDIA systems recognition and training select CUDA when Torch reports it available. Apple MPS handles embedding and training when available. Detection uses CPU on Apple because the pinned Torchvision NMS path requires it. Set `DEVICE=cpu` to select CPU explicitly. The setup scripts select CPU or CUDA wheels on Linux and Windows. Use `VISITRACK_TORCH_INDEX` to override their selection. [facenet-pytorch 2.6.0](https://pypi.org/project/facenet-pytorch/2.6.0/)

Use `visitrack doctor` for the resolved installation, GPU capability and weight path. In **System**, select **Download baseline weights** to start a job with progress. For offline use, put the official release artifact `20180402-114759-vggface2.pt` under `VISITRACK_DATA_DIR/models/`. Its verified SHA-256 is `281cebca8662831adb987a874bdcb36e73f5b1c6dc5ee5878f305e985625d99b`. The running app uses the stored file. [Official release](https://github.com/timesler/facenet-pytorch/releases/tag/v2.2.9)

The browser camera needs localhost or HTTPS. Allow camera access at the site prompt. If the camera remains unavailable, check the browser and OS camera privacy settings, close video-call apps, then choose the camera in **Settings**. On Linux under a VM or WSL, the browser must have access to the physical device.

## Setup and test variables

| Name | Required | Default | Description |
| --- | --- | --- | --- |
| `VISITRACK_PYTHON` | No | First supported interpreter found by the setup script | Selects an interpreter for virtual environment creation. |
| `VISITRACK_TORCH_INDEX` | No | Selected by the platform script | Overrides the package index used to install Torch. |
| `VISITRACK_TEST_PYTHON` | No | `python` | Python executable used by the Playwright test server. |
| `VISITRACK_TEST_BROWSER` | No | Playwright's Chromium installation | Optional Chromium executable for the browser tests. |
| `VISITRACK_TEST_JOB_DELAY` | No | `0` outside tests | Adds a delay to jobs in mock mode. The browser fixture sets it to four seconds. |
| `VISITRACK_SCREENSHOTS` | No | Unset | Captures the two dashboard images in `docs/screenshots/` during the browser test. |
| `TOP_K` | No | `5` | Parsed by the configuration module. Recognition scoring uses the persisted **Scoring strategy** and **Prototype count** settings. |

## Upgrade and backups

1. Stop VisiTrack and run `visitrack backup /path/to/visitrack-backup.zip`. Add `--include-datasets` to include managed datasets. The archive includes the SQLite database, saved settings and registered model checkpoints. The database can contain biometric data.
2. Update the checkout, refresh pinned dependencies, and run `visitrack migrate` or start the launcher. The original SQLite schema is upgraded automatically. Unconsented legacy enrollments are flagged for re-enrollment.
3. To import a former JSON/CSV ledger, run `visitrack migrate --legacy /path/to/old/data --timezone Asia/Kolkata`, using the original computer’s zone. The migration imports people and attendance. Re-enroll migrated people with fresh consent.
4. Restore with `visitrack restore /path/to/visitrack-backup.zip --data-dir /path/to/new-data`. Set `VISITRACK_DATA_DIR` to the restored folder and clear any obsolete `DATABASE_URL` override. Put your separately stored biometric key back in service. Job logs and resumable optimizer artifacts are outside the backup. Existing session tokens are replaced on restore.

Use PostgreSQL-native backup tooling for a PostgreSQL deployment.

## Optional LAN and Docker

Create an admin locally first. Then run `visitrack serve --host 0.0.0.0 --https --tls-name <reachable-name-or-IP>` for trusted LAN testing. Install or trust the generated certificate on client devices if required by the browser. The certificate is under `VISITRACK_DATA_DIR/tls`. Set `VISITRACK_ALLOWED_HOSTS` for any additional exact hostnames and use explicit `CORS_ORIGINS` only when the UI is served separately. A localhost bind is the default.

```bash
docker build -t visitrack-local .
docker run -d --name visitrack-local -p 127.0.0.1:8000:8000 -v visitrack-data:/data visitrack-local
docker exec -it visitrack-local python -m visitrack create-admin --username admin
```

The image builds the React app and serves it with FastAPI. The browser still controls the client webcam. The Compose image in [Docker](../DOCKER.md) is the tested route. The Docker workflow checks a backend-only build separately from local ML testing.

## Verification

The test suite uses an isolated SQLite database, fake-camera frames and mock inference for the web path. The training tests run Torch on CPU with generated data, including interruption and resume. A real-model smoke check used the official VGGFace2 weights and the NASA astronaut example distributed by scikit-image. The original 512-pixel image was rejected because the face was too small. A closer framing produced 512-dimensional embeddings. Darkened and blurred copies were rejected. This is a quality-gate smoke check on one example. [Sample attribution](https://scikit-image.org/docs/stable/api/skimage.data.html#skimage.data.astronaut)

The CPU smoke used an AMD Ryzen 7 7840HS with PyTorch 2.2.2+cpu and two Torch threads. The CUDA run automatically selected this laptop's RTX 4050 with PyTorch 2.2.2+cu121. Each variant ran six times per device. Warm medians use the final five frames.

| 302 × 302 frame | Pass count on each device | CPU warm median | CUDA warm median |
| --- | --- | --- | --- |
| Closer framing | 6/6 | 143.7 ms | 107.9 ms |
| Brightness 25% | 0/6 | 35.0 ms | 46.3 ms |
| Gaussian blur radius 5 px | 0/6 | 31.8 ms | 56.1 ms |

The first accepted frame took 2,973.0 ms on CPU and 6,055.5 ms on CUDA, including detector and embedder initialization. Rejected frames run detection and quality checks only.

Backend tests and the CPU synthetic smoke ran locally on Python 3.10, 3.11 and 3.12. The optional FAISS add/search/removal test passed with `faiss-cpu==1.8.0.post1` on Python 3.11. SQLite backup/restore, the launcher over HTTP and HTTPS, and Playwright enrollment, kiosk, exports and job cancellation also passed locally. CI workflows are configured to repeat the automated checks.

A later session verified physical-webcam enrollment and kiosk check-in with the real CUDA model under WSL 2. The ledger entry matched the dashboard, report, and CSV export. An [official LFW run](TRAINING.md#accuracy-on-lfw), the Compose CPU image, and the standalone Windows and Linux CPU builds followed on 23 December 2026. On Windows the integrated webcam streamed to the packaged app through Edge. Physical-webcam check-out, accuracy with real participants, Apple MPS, CUDA builds, and macOS are to be confirmed. The timings above cover one repeated public image.

Regenerate the historical theme screenshots from the virtual environment.

```bash
cd frontend
npm ci
npm run build
npx playwright install chromium
VISITRACK_SCREENSHOTS=1 npm run test:e2e
```

The fake camera video is drawn at test time. The PNGs under `docs/screenshots` depict generated test records. The current documentation images under `docs/images` also use a demo instance.

## Related documents

- [Installation and setup](../README.md#installation-and-setup)
- [Configuration](../README.md#configuration)
- [Architecture](ARCHITECTURE.md)
- [Privacy](../PRIVACY.md)
