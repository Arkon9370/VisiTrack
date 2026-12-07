# VisiTrack

VisiTrack runs face-based attendance on one laptop. The browser handles the webcam and FastAPI serves the React app, attendance API and admin workspace on the same local port. SQLite, model files and datasets stay on the laptop. Training and preprocessing run in a local subprocess.

![VisiTrack attendance overview in light mode](docs/screenshots/overview-light.png)

[Dark-mode screenshot](docs/screenshots/overview-dark.png) · [Architecture](docs/ARCHITECTURE.md) · [Operations](docs/OPERATIONS.md)

## Quick start

Install Python 3.10–3.12 and Node.js 22 with npm. Clone the repository and run the commands from its root.

**macOS and Linux**

```bash
./scripts/setup.sh
.venv/bin/python -m visitrack serve
```

`VISITRACK_PYTHON=python3.11 ./scripts/setup.sh` selects a different installed interpreter. Use the CPU-specific procedure in [Operations](docs/OPERATIONS.md) for smaller CPU-only installs on Linux. The launch command is also available as `visitrack serve` after activating the virtual environment.

**Windows PowerShell**

```powershell
.\scripts\setup.ps1
.\.venv\Scripts\python.exe -m visitrack serve
```

The launcher migrates the database, builds or reuses the frontend and opens **http://localhost:8000**. Create the first admin, check camera access, then use **Prepare the model** to download the baseline once. To provision a laptop offline, place the verified weights in its data directory using the instructions in [Operations](docs/OPERATIONS.md). See **System** or run `visitrack doctor` for setup diagnostics.

1. Enroll a person with their consent and capture the seven prompted views. Crop retention and training use are separately optional.
2. Open **Kiosk**, enable the camera, and choose **Check in** or **Check out**. The kiosk requires consecutive matching frames.
3. View **Reports** for local-time attendance and CSV or XLSX export. Review **People** to re-enroll, deactivate or erase an enrolled person.
4. Use **Datasets** to import authorized identity folders or ZIPs, capture samples or copy consented enrolled crops. **Training** and **Models** show run metrics, threshold calibration, and promotion or rollback. See [Datasets](docs/DATASETS.md) and [Training](docs/TRAINING.md).

## Local architecture

```text
Browser (React) ── REST / JPEG WebSocket / SSE ── FastAPI
                                                   ├── SQLite + in-memory gallery
                                                   ├── Torch detector and embedder
                                                   └── job subprocess ── local files and checkpoints
```

The default listener is `127.0.0.1`. Admin routes use signed tokens and role checks. VisiTrack can encrypt embeddings and stored images with a local key. Read [Security](SECURITY.md) and [Privacy](PRIVACY.md) before enrolling people.

## Verification and limitations

| Dataset | Baseline EER | Fine-tuned EER | TAR at FAR 0.1% |
| --- | --- | --- | --- |
| Consented local deployment data | Pending | Pending | Pending |
| LFW official-pairs evaluation | Pending | Pending | Pending |

- The default similarity threshold is a starting value. Use consented deployment data and review how the threshold affects false accepts and false rejects.
- Head-movement liveness is a weak check. Replayed video or masks can defeat it. Pose gating uses a coarse five-landmark estimate.
- Synthetic smoke metrics check the training and activation pipeline. They provide no estimate of real attendance accuracy. Small-data fine-tuning can degrade verification on unseen people.
- VisiTrack targets one laptop and one server process. Docker is optional. Verification details and platform limits are in [Operations](docs/OPERATIONS.md).
- Obtain appropriate consent and provide a practical attendance alternative where needed. Biometric attendance may be subject to privacy and employment laws, including India’s DPDP Act or the GDPR. This is not legal advice. [Privacy](PRIVACY.md)

## Development

Use `python -m pip install -r requirements-dev.txt -e .`, then `pytest`, `ruff check .`, and `mypy core backend`. For UI development, start the backend on port 8000, then run `npm ci` and `npm run dev` from `frontend/`. The Vite proxy forwards the API and WebSocket routes. See [Operations](docs/OPERATIONS.md) for Playwright and screenshot commands.
