# VisiTrack

VisiTrack records webcam-based attendance and provides local tools for enrollment, reporting, dataset preparation, and model evaluation.

## Project status

**Overall stage**

Working local application with deployment validation in progress.

**Last updated**

December 23, 2026.

| Feature                                                             | Status      | Notes                                                                                                     |
| ------------------------------------------------------------------- | ----------- | --------------------------------------------------------------------------------------------------------- |
| Admin setup and sign-in                                             | Completed   | Browser and backend tests covered initial setup, sign-in, role checks, and retry limits.                  |
| Enrollment and kiosk check-in                                       | Completed   | Verified with a physical webcam and CUDA under WSL 2. Photo review and retakes also passed browser tests. |
| Kiosk check-out                                                     | Completed   | Verified with the fake camera in Playwright. Physical-camera check-out is to be confirmed.                |
| Dashboard, reports, and exports                                     | Completed   | A live check-in matched the dashboard, report, and CSV. Playwright covered CSV and XLSX downloads.        |
| Consent, deletion, encryption, and time zones                       | Completed   | Integration tests covered these controls on isolated SQLite databases.                                    |
| Dataset import and preprocessing                                    | Completed   | Tested ZIP import, preprocessing, duplicate handling, and identity-disjoint splits using generated data.  |
| Training, calibration, promotion, and rollback                      | Completed   | Tested with generated data. Production-dataset results are to be confirmed.                               |
| Local launch and SQLite maintenance                                 | Completed   | HTTP, HTTPS, migrations, backup, and restore were verified locally.                                       |
| Docker CPU image, standalone Windows and Linux CPU builds           | Completed   | Built locally. The container and the Windows app were tested with the real model, and the Linux app with its offline self-test. |
| CUDA builds, macOS, Apple MPS, PostgreSQL, and Kaggle               | In Progress | Implementation or setup instructions exist. End-to-end verification is to be confirmed.                   |
| Official LFW evaluation                                             | Completed   | 99.33% on the 6,000 official pairs. See [Measured accuracy](#measured-accuracy).                          |
| Production accuracy                                                 | In Progress | Results with a webcam and real participants are to be confirmed.                                          |
| Shared deployment across multiple kiosks                            | Planned     | Documented as a possible expansion. Scope and schedule are to be confirmed.                               |

## Table of contents

1. [Project status](#project-status)
2. [Overview](#overview)
3. [Key features](#key-features)
4. [Measured accuracy](#measured-accuracy)
5. [Screenshots](#screenshots)
6. [Tech stack](#tech-stack)
7. [Architecture](#architecture)
8. [Project structure](#project-structure)
9. [Prerequisites](#prerequisites)
10. [Installation and setup](#installation-and-setup)
11. [Configuration](#configuration)
12. [Running the application](#running-the-application)
13. [User guide](#user-guide)
14. [API reference](#api-reference)
15. [Testing](#testing)
16. [Troubleshooting](#troubleshooting)
17. [Roadmap](#roadmap)
18. [Contributing, licence, and acknowledgements](#contributing-licence-and-acknowledgements)

## Overview

Manual sign-in separates attendance records from identity verification and makes reconciliation a separate task. VisiTrack groups enrollment, webcam verification, and attendance reporting in one application for operators administering a single trusted laptop.

The browser supplies the webcam. FastAPI serves the administration interface and kiosk from the same origin. SQLite and the local filesystem hold attendance data, model files, and datasets.

Baseline weights require one explicit download or offline installation. The default match threshold is supported by the [LFW measurement](#measured-accuracy). Real accuracy depends on the camera, lighting, population, and calibration data. The head-turn check blocks a printed photo but not a replayed video or a mask. Keep an alternative attendance procedure and obtain appropriate consent before enrollment. See [Privacy](PRIVACY.md) and [Security](SECURITY.md).

## Key features

1. Review seven webcam views during enrollment and retake any photo that fails the quality checks. Enrollment refuses photos of two different people and faces that are already enrolled.
2. Confirm attendance through a kiosk that requires a head turn and consecutive matching frames, and limits duplicate events.
3. Review daily attendance, filter by person or date, and export CSV or XLSX.
4. Record consent, control optional crop retention and training participation, and fulfill erasure requests.
5. Import datasets, inspect preprocessing results, train a candidate, and compare it with the baseline before promotion.
6. Run database migrations, diagnostics, backup, and restore from the command line.

## Measured accuracy

Measured on [Labeled Faces in the Wild](docs/DATASETS.md) with the pretrained FaceNet weights and this app's own face selection and matching rules.

| Test | Result |
| --- | --- |
| Official LFW verification, 6,000 pairs, 10 folds | 99.33% ± 0.11% |
| Enrolled people recognised at the default threshold, 127 people and 635 new photos | 95.3% |
| Enrolled people named as someone else, same photos | 0.3% |
| People who never enrolled but were accepted, 6,818 photos | 0.9% |
| Enrollment sets with one wrong person's photo that were refused | 99.2% |
| Genuine enrollment sets refused by mistake, 127 sets | 3.1% |

Each figure is for a single photo. The kiosk also needs five matching frames in a row and a head turn. LFW holds press photos of public figures, so results with a webcam and your own participants will differ. The weights are pretrained and were not trained by this project. See [how to repeat the measurement](docs/TRAINING.md#accuracy-on-lfw).

## Screenshots

The screenshots show a running demo with generated records and a fake camera. The photo rejection uses a controlled test response. Training figures describe generated data.

| Screen | Caption |
| --- | --- |
| [Dashboard in light mode](docs/images/01-overview-light.png) | Attendance counts, the event timeline, and recognition attempts. |
| [Dashboard in dark mode](docs/images/02-overview-dark.png) | The same demo records in dark mode. |
| [Enrollment photo review](docs/images/07-enrollment-retake.png) | A rejected demo photo accompanied by quality issues and retake guidance. |
| [Kiosk check-in](docs/images/10-kiosk-check-in.png) | A confirmation that the kiosk recorded the demo check-in. |
| [Attendance reports](docs/images/14-attendance-reports.png) | Date and person filters, attendance rows, and export controls. |

![VisiTrack dashboard in light mode with generated check-in and check-out records](docs/images/01-overview-light.png)

The [user guide](#user-guide) links to the remaining workflow screenshots.

## Tech stack

The last column describes technical benefits. See [Design decisions](docs/DECISIONS.md) for documented choices.

### Frontend

| Technology | Version | Used For | Why It Was Chosen |
| --- | --- | --- | --- |
| React and React DOM | 18.3.1 | Administration interface and kiosk | Reusable components for stateful browser screens. |
| React Router DOM | 7.18.8 | Client-side navigation | Maps URLs to screens in a single-page application. |
| TypeScript | 5.9.3 | Frontend source | Checks data and component interfaces during development. |
| Node.js | 22 | Frontend build runtime | Runs the JavaScript build and test toolchain. |
| Vite | 6.4.6 | Development server and frontend assets | Supports local development and builds static assets for FastAPI. |
| Recharts and Lucide React | 2.15.4 and 0.468.0 | Charts and interface icons | Provides React-based presentation components. |

### Backend and storage

| Technology | Version | Used For | Why It Was Chosen |
| --- | --- | --- | --- |
| Python | 3.10–3.12 | Application, worker, and CLI | Shared runtime for the web API and recognition code. |
| FastAPI and Uvicorn | 0.162.5 and 0.54.0 | HTTP API, WebSockets, and static assets | Supports typed endpoints and concurrent browser connections. |
| SQLAlchemy and Alembic | 2.0.59 and 1.20.1 | Database access and migrations | Defines the database schema and provides repeatable upgrades. |
| SQLite | 3.54.1 in the audit environment | Default local database | Stores records in one file and requires no separate database service. |
| Pydantic and openpyxl | 2.14.4 and 3.1.5 | Input validation and XLSX export | Validates structured input and writes spreadsheet files. |

### Recognition and verification

| Technology | Version | Used For | Why It Was Chosen |
| --- | --- | --- | --- |
| PyTorch and Torchvision | 2.2.2 and 0.17.2 | Inference, training, and image-processing operations | Provides CPU execution and conditional accelerator support. |
| facenet-pytorch | 2.6.0 | MTCNN detection and VGGFace2-pretrained FaceNet embeddings | Provides pretrained detector and embedding components. |
| Pillow and NumPy | 10.2.0 and 1.26.4 | Image processing and vector operations | Supports local image decoding and numerical processing. |
| pytest and Playwright | 9.2.0 and 1.56.1 | Backend and browser tests | Supports isolated databases and repeatable fake-camera tests. |

## Architecture

### System components

```mermaid
flowchart LR
    Browser["React administration and kiosk"] --> API["FastAPI and Uvicorn"]
    API --> ML["Detection, quality checks, and embedding"]
    ML --> Gallery["In-process model-specific gallery"]
    API --> DB[("SQLite")]
    API --> Worker["Local job subprocess"]
    Worker --> Files[("Datasets, model weights, and job artifacts")]
    Worker --> DB
```

FastAPI serves the browser and coordinates recognition and background work. The default layout uses one application process and one job slot. Training and preprocessing run in a child process.

### Data flow

```mermaid
flowchart TD
    Camera["Browser camera"] --> Frame["JPEG frame held in memory"]
    Frame --> Check{"Frame passes checks?"}
    Check -->|No| Feedback["Return quality feedback"]
    Check -->|Yes| Embed["Compute embedding"]
    Embed --> Enroll["Enrollment with consent"]
    Enroll --> Storage[("Embedding and optional crop storage")]
    Embed --> Match["Kiosk gallery match"]
    Match --> Vote["Consecutive-match and duplicate checks"]
    Vote --> Ledger[("Attendance ledger")]
    Ledger --> Report["Dashboard and exports"]
```

The enrollment path saves embeddings and can retain crops with permission. The kiosk uses frames for recognition and records the attendance outcome.

### Main request sequence

```mermaid
sequenceDiagram
    participant B as Browser kiosk
    participant A as Attendance API
    participant R as Recognition and gallery
    participant D as SQLite ledger
    B->>A: Request a check-in session
    A-->>B: Short-lived session token
    B->>A: Open WebSocket and send a frame
    loop Until a terminal result
        A->>R: Check frame, match embedding and follow the head turn
        R-->>A: Quality and match result
        A-->>B: Return feedback when another frame is needed
    end
    opt Valid match and attendance transition
        A->>D: Record attendance and recognition outcome
    end
    A-->>B: Return the result
```

The browser sends the next frame after receiving the previous result. The server applies the session, quality, and attendance rules before reporting success.

### Database relationships

```mermaid
erDiagram
    USERS ||--o{ FACE_EMBEDDINGS : owns
    USERS ||--o{ FACE_CROPS : owns
    USERS ||--o{ ATTENDANCE_EVENTS : records
    USERS o|--o{ AUTHENTICATION_EVENTS : identifies
```

These lines show SQLite foreign keys. Separate tables hold admin accounts, audit entries, model versions, application settings, and jobs. Model names on attendance records are application references. See [Architecture](docs/ARCHITECTURE.md) for storage and security boundaries.

## Project structure

| Path | Purpose |
| --- | --- |
| `frontend/` | React screens, camera handling, and Playwright fixtures. |
| `backend/` | FastAPI routes, SQLAlchemy models, migrations, and job supervision. |
| `core/` | Detection, embeddings, quality checks, liveness, and matching. |
| `training/` and `evaluation/` | Dataset preparation, model training, and verification protocols. |
| `visitrack/` and `scripts/` | Launcher, maintenance commands, and platform setup scripts. |
| `tests/` | Backend, security, calibration, pipeline, and maintenance tests. |
| `docs/` | Architecture, operator guides, audit history, and images. |

## Prerequisites

1. Git, Python 3.10–3.12 with virtual environment support, and Node.js 22 with npm.
2. A browser with webcam access for enrollment and attendance. Use localhost or HTTPS.
3. Disk space for the Python packages, frontend dependencies, baseline weights, and any datasets or backups. GPU-specific packages may require additional downloads.
4. A compatible NVIDIA driver for CUDA acceleration. CPU operation is supported. Apple MPS verification is to be confirmed.
5. Docker Engine or Docker Desktop only for the container option.

## Installation and setup

Clone the repository if you need a checkout. These setup commands apply to a revision that includes both `visitrack/` and `frontend/`. If your checkout lacks either directory, obtain the matching revision before continuing.

```bash
git clone https://github.com/Arkon9370/VisiTrack.git
cd VisiTrack
```

Verification took place in WSL 2, with a host browser for the live webcam workflow and Chromium for the isolated demo. The Docker CPU image and the standalone Windows and Linux CPU builds were also built and tested. `scripts/setup.ps1` was tested on Windows with the CPU packages. macOS is to be confirmed.

### Windows without Docker

Install a supported Python and Node.js version. In PowerShell, run:

```powershell
.\scripts\setup.ps1
.\.venv\Scripts\python.exe -m visitrack doctor
```

### WSL 2, macOS, or Linux without Docker

In WSL 2, install Python and Node.js inside the Linux distribution and run these commands there. On macOS or Linux, use the local shell.

```bash
./scripts/setup.sh
.venv/bin/python -m visitrack doctor
```

For WSL 2, open the app through a browser with access to the Windows webcam. `VISITRACK_PYTHON` selects an installed interpreter and `VISITRACK_TORCH_INDEX` overrides the setup script's Torch package index. See [Operations](docs/OPERATIONS.md#install-and-launch) for the CPU-only installation and offline weights.

### Docker on a supported host

Start Docker Engine on Linux or Docker Desktop on Windows or macOS. For WSL 2, enable Docker integration for the distribution if running the Docker CLI there. These commands use the repository's CPU image recipe and publish only to loopback.

```bash
docker build -t visitrack-local .
docker run -d --name visitrack-local -p 127.0.0.1:8000:8000 -v visitrack-data:/data visitrack-local
docker exec -it visitrack-local python -m visitrack create-admin --username admin
```

Compose is the tested route. See [Docker](DOCKER.md). The configured CI job builds and checks a backend-only variant of this simpler image.

## Configuration

Set optional variables in the shell or in a local `.env` read by the launcher. Shell values take precedence. The **Settings** page saves supported runtime overrides in the database. Copy [the example environment file](.env.example) as a starting point and keep local credentials out of version control.

| Name | Required | Default | Description |
| --- | --- | --- | --- |
| `VISITRACK_ENV` | No | `development` | Application mode. Production rejects historical placeholder signing secrets and mock recognition. |
| `LOG_LEVEL` | No | `INFO` | Application log level. |
| `VISITRACK_DATA_DIR` | No | `data/` in the checkout | Database, weights, datasets, and job files. |
| `DATABASE_URL` | No | SQLite at `VISITRACK_DATA_DIR/visitrack.db` | SQLAlchemy connection URL. |
| `VISITRACK_TIMEZONE` | No | System zone, otherwise `Asia/Kolkata` | Initial IANA time zone for attendance and reports. |
| `VISITRACK_ALLOWED_HOSTS` | No | `localhost,127.0.0.1,::1,testserver` | Comma-separated HTTP host names. |
| `CORS_ORIGINS` | No | Empty | Additional allowed web origins. |
| `JWT_SECRET` | No | Random key persisted in the data directory | Signs administrative access tokens. |
| `JWT_ALGORITHM` | No | `HS256` | JWT signing algorithm. |
| `JWT_EXPIRE_MINUTES` | No | `480` | Administrative token lifetime in minutes. |
| `VISITRACK_ENCRYPTION_KEY` | Conditional | Unset | Fernet key if using environment-based biometric encryption. |
| `VISITRACK_ENCRYPTION_KEY_FILE` | Conditional | Unset | Path to a Fernet key file. Configure one encryption key source. |
| `MODEL_VERSION` | No | `facenet-vggface2-baseline` | Baseline registry name. |
| `MODEL_PATH` | No | Unset | Optional trusted baseline checkpoint path. |
| `DEVICE` | No | `auto` | Requests automatic selection, CPU, CUDA, or MPS. Unavailable accelerators fall back to CPU. |
| `VISITRACK_CPU_THREADS` | No | Smaller of 4 and the detected CPU count | Torch CPU thread limit. |
| `INDEX_BACKEND` | No | `BRUTE_FORCE` | Search backend. `FAISS` requires a separately installed FAISS package. |
| `FACE_IMAGE_SIZE` | No | `160` | Face crop side length in pixels. |
| `MIN_FACE_SIZE` | No | `40` | Minimum detector face size in pixels. |
| `DETECTOR_CONFIDENCE_THRESHOLD` | No | `0.90` | Minimum detection confidence for the quality gate. |
| `QUALITY_MIN_BLUR_SCORE` | No | `60.0` | Minimum blur score. |
| `QUALITY_MIN_BRIGHTNESS` | No | `40.0` | Minimum image brightness. |
| `QUALITY_MAX_BRIGHTNESS` | No | `235.0` | Maximum image brightness. |
| `QUALITY_MIN_FACE_SIZE_RATIO` | No | `0.05` | Smallest share of the frame a face may fill. |
| `QUALITY_MAX_ABS_YAW` | No | `35.0` | Maximum absolute yaw estimate. |
| `FACE_MATCH_THRESHOLD` | No | `0.72` | Fallback similarity threshold when no applicable calibration or override exists. |
| `LIVENESS_ENABLED` | No | `true` | Asks for a small head turn at enrollment and at the kiosk. Set it to `false` with mock recognition, whose generated faces cannot turn. |
| `ENROLLMENT_MIN_SIMILARITY` | No | `0.50` | Lowest typical similarity between one enrollment photo and the others. Lower scores are treated as a different person. |
| `LIVENESS_MIN_CONFIDENCE` | No | `0.6` | Minimum head-movement confidence. |
| `RECOGNITION_FRAME_INTERVAL` | No | `5` | Kiosk frame rate in frames per second. |
| `TEMPORAL_VOTE_WINDOW` | No | `5` | Number of consecutive matching frames. |
| `ATTENDANCE_COOLDOWN_SECONDS` | No | `60` | Duplicate-event cooldown in seconds. |
| `WORK_START` | No | `09:00` | Initial workday start time. |
| `WORK_END` | No | `17:00` | Initial workday end time. |
| `VISITRACK_MOCK_ML` | No | `false` | Demo recognition for an isolated development data directory. |

Setup and test variables are listed in [Operations](docs/OPERATIONS.md#setup-and-test-variables).

## Running the application

### Standalone Windows and Linux builds

[GitHub Releases](https://github.com/Arkon9370/VisiTrack/releases) is the distribution point for tagged builds. Select a complete archive, or all its numbered parts, for your system. Keep the executable and its `_internal` folder together after extraction. The bundled frontend and backend run on the same port and use the system browser.

| Asset suffix | System | Choose this build when |
| --- | --- | --- |
| `windows-x64-cpu.zip` | Windows x64 | You want the smaller download and CPU inference. |
| `windows-x64-cuda.zip` | Windows x64 | You want NVIDIA acceleration with CPU fallback. |
| `linux-x64-cpu.tar.gz` | Linux x64 | You want the smaller download and CPU inference. |
| `linux-x64-cuda.tar.gz` | Linux x64 | You want NVIDIA acceleration with CPU fallback. |

- The Linux release build targets Ubuntu 22.04 or a compatible x64 distribution with glibc 2.35 or newer. The Windows build targets current x64 Windows. Use an installed browser with camera support. Python, Node.js, and Docker are unnecessary for running the extracted app.
- Plan for at least 8 GB of system RAM and 2 GB of free space for the CPU bundle and baseline, or 10 GB of free space for the CUDA archive, parts, and extraction. These are planning figures. Datasets and training runs require additional storage and memory.
- CUDA wheels use CUDA 12.1. NVIDIA lists minimum driver versions 525.60.13 on Linux and 527.41 on Windows. The system CUDA Toolkit is unnecessary. [NVIDIA CUDA 12.1 release notes](https://docs.nvidia.com/cuda/archive/12.1.0/cuda-toolkit-release-notes/index.html)
- On Linux the app needs the host loader and glibc. The CPU bundle uses Pillow and PyTorch for image processing. The clean-container check is documented in [Releasing](RELEASING.md). On Windows an unsigned executable can trigger SmartScreen or antivirus checks. Verify the archive checksum and follow your system's trust policy.

On Windows, open PowerShell in the extracted folder and run:

```powershell
.\visitrack.exe
```

On Linux, open a shell in the extracted folder and run:

```bash
./visitrack
```

The launcher prints the local URL and opens the browser automatically. It tries port 8000 first and chooses a free port if the requested port is busy. Create an admin, then use **System → Download baseline weights**. The 112 MB baseline download runs once, displays progress, and verifies its checksum. For offline use, place the official `20180402-114759-vggface2.pt` file in the models directory. [Official baseline file](https://github.com/timesler/facenet-pytorch/releases/download/v2.2.9/20180402-114759-vggface2.pt)

| Launcher option | Purpose |
| --- | --- |
| `--port 8001` | Prefer another port. `--port 0` chooses any free port. `VISITRACK_PORT` sets the default. |
| `--no-browser` | Print the URL without launching a browser. |
| `--device auto` | Use CUDA when available on Windows or Linux, otherwise CPU. |
| `--device cpu` or `--device cuda` | Select CPU or prefer CUDA with CPU fallback. The launcher reports the device selected. |
| `--models-dir PATH` | Set the location of downloaded baseline weights. `VISITRACK_MODELS_DIR` provides the environment equivalent. |
| `--version` | Print the packaged version and exit. |
| `--selftest` | Check the server, frontend, worker and CPU inference offline, then exit. |

The standalone app keeps its database, local `.env`, logs, datasets and models in `%LOCALAPPDATA%\visitrack` on Windows or `~/.local/share/visitrack` on Linux. `VISITRACK_DATA_DIR` overrides the directory. The default models subdirectory is `models`. Keep a separate backup of baseline weights stored in an alternate models directory.

Download `SHA256SUMS.txt` next to the assets. On Linux, run `sha256sum --ignore-missing -c SHA256SUMS.txt`. On Windows, compare `Get-FileHash .\<downloaded-file> -Algorithm SHA256` with the matching line. Verify each part before reassembling a split archive. The release notes include the exact reassembly command for each split archive. [Build, checksum and reassembly instructions](RELEASING.md)

### Run from source or Docker

Activate the environment, then run:

```bash
visitrack serve
```

Open `http://localhost:8000` if the launcher does not open a browser. Use `visitrack serve --no-browser` to suppress browser launch. The container uses the same local URL after the port mapping above. Stop a foreground server with Ctrl+C. For a container, run `docker stop visitrack-local`.

## User guide

### Create an administrator and prepare the model

1. Open the app and use **Create admin account** when first-run setup appears. Enter a username and a password of 12–72 UTF-8 bytes. [First admin screen](docs/images/03-first-admin.png)
2. Select **Detect cameras** on the welcome screen and choose a camera if needed. Allow browser camera access. [First-run setup](docs/images/04-first-run-setup.png)
3. Open **System** and download the baseline weights if the model is unavailable. Wait for the job to finish and confirm model readiness. [System](docs/images/24-system.png)
4. On subsequent visits, sign in using the exact username and password. [Sign-in screen](docs/images/05-sign-in.png)

![VisiTrack welcome screen with camera, baseline model, and enrollment setup panels](docs/images/04-first-run-setup.png)

### Enroll a person and review photos

1. Select **Enroll person**, enter a name and an optional employee ID, record consent, and choose whether to retain crops or permit training use. Select **Enable camera**. [Enrollment camera](docs/images/06-enrollment-camera.png)
2. Follow each pose prompt and select **Capture photo**. Review the still image and check result. Select **Retake photo** for any reported issue. [Photo requiring a retake](docs/images/07-enrollment-retake.png)
3. Select **Use photo** after a pass. Repeat for all seven views and select **Save enrollment**. The app confirms how many images were used. Two people can share a name if at least one has an employee ID. If the face already belongs to someone, re-enroll that person or tick the box confirming this is someone else. [Accepted photo](docs/images/08-enrollment-photo-approved.png) and [enrollment confirmation](docs/images/09-enrollment-complete.png)

![Enrollment review showing a captured demo frame and three reasons to retake it](docs/images/07-enrollment-retake.png)

### Check in and check out

1. Open the kiosk and enable the camera. Select **Check in**, slowly turn your head the way the screen asks, and hold still while the app compares several frames. The confirmation shows the person and time. [Check-in confirmation](docs/images/10-kiosk-check-in.png)
2. Select **Check out** when leaving. The kiosk displays a separate confirmation. [Check-out confirmation](docs/images/11-kiosk-check-out.png)

![Kiosk confirming a check-in for the generated demo participant](docs/images/10-kiosk-check-in.png)

### Review people, reports, and logs

1. Open **People** and select **View** to inspect an enrollment, open its attendance history, re-enroll, or deactivate it. For an authorized erasure, follow [Privacy](PRIVACY.md). [People directory](docs/images/12-people-directory.png) and [person details](docs/images/13-person-details.png)
2. Open **Reports**. Set the date range and person, select **Apply filters**, and choose **Export CSV** or **Export XLSX**. The export uses the applied report filters. [Attendance reports](docs/images/14-attendance-reports.png)
3. Open **Activity logs** to select the recognition or audit log. [Recognition log](docs/images/15-activity-logs.png) and [audit log](docs/images/27-audit-log.png)

![Attendance report showing two demo events and the export controls](docs/images/14-attendance-reports.png)

### Prepare a dataset and evaluate a model

1. Open **Datasets**, select **Import dataset**, choose the source, and document permitted use. [Dataset import form](docs/images/16-dataset-import.png)
2. After import, refresh the list, select **Inspect**, and run **Preprocess**. Check image counts, rejects, and the identity split. [Preprocessed dataset](docs/images/17-dataset-preprocessed.png)
3. Open **Training**, select **New run**, and configure a dataset and preset. Start the job and inspect its results. [Training setup](docs/images/18-training-setup.png), [job progress](docs/images/25-training-in-progress.png), and [training results](docs/images/19-training-results.png)
4. In **Models**, inspect the candidate and select **Evaluate or calibrate**. Review the comparison and any saved threshold before promotion. [Calibration options](docs/images/20-model-calibration.png) and [model evaluation](docs/images/21-model-evaluation.png)
5. Select **Promote model** when appropriate. The re-embedding job must finish before activation. See [Training and verification](docs/TRAINING.md#evaluation-and-activation) for the override and rollback behavior. [Promotion confirmation](docs/images/22-model-promotion.png) and [activated demo model](docs/images/26-model-activated.png)

![Model evaluation screen comparing a generated candidate with the demo baseline](docs/images/21-model-evaluation.png)

### Review settings and system health

1. Open **Settings** to view the time zone, work schedule, recognition controls, camera selection, and retention. [Settings](docs/images/23-settings.png)
2. Open **System** to review device information, model readiness, and recent jobs. Select **Doctor diagnostics** to run diagnostics. [System](docs/images/24-system.png)

![System page showing runtime information, model readiness, and recent jobs](docs/images/24-system.png)

## API reference

API routes use the `/api/v1` prefix. Interactive OpenAPI documentation is available at `http://localhost:8000/docs` when the local server is running. Protected routes require a signed bearer token and enforce role checks.

| Method and route | Purpose |
| --- | --- |
| `GET /health` | Read application, database, and model health metadata. |
| `POST /auth/setup`, `POST /auth/admin/login` | Create the initial administrator or authenticate an existing account. |
| `POST /recognition/capture-preview`, `POST /recognition/register` | Review an enrollment frame and save an enrollment. |
| `POST /kiosk/session/{action}`, `WS /kiosk/stream/{action}/{token}` | Start a check-in or check-out session and stream frames. |
| `GET /admin/dashboard`, `GET /admin/reports` | Read attendance aggregates and reports. Use `format=csv` or `format=xlsx` for export. |
| `POST /datasets/import`, `POST /datasets/{dataset_id}/preprocess` | Queue dataset ingestion or preprocessing. |
| `POST /jobs/train`, `GET /jobs/{job_id}/events` | Start training and stream job updates. |
| `POST /models/{name}/evaluate`, `POST /models/{name}/promote` | Evaluate or promote a model. |

## Testing

From an activated environment, install development requirements and run the backend suite.

```bash
python -m pip install -r requirements-dev.txt -e .
python -m pytest
ruff check .
mypy core backend
```

For frontend checks and the browser workflow, run:

```bash
cd frontend
npm ci
npm run lint
npm run typecheck
npm run build
npx playwright install chromium
npm run test:e2e
```

The browser test uses an isolated SQLite database and generated camera frames. Tests in `tests/test_real_model.py` use the real detector and FaceNet weights. They are skipped until you run `python -m scripts.fetch_test_assets`, which downloads the weights and two public-domain NASA portraits. Optional Torch and FAISS tests depend on the packages installed. The latest local run passed 75 backend tests and one Playwright workflow. See [Operations](docs/OPERATIONS.md#verification) for platform coverage and benchmark scope.

## Troubleshooting

| Symptom | Check |
| --- | --- |
| Sign-in returns invalid credentials | Verify the exact username. If needed, use `visitrack create-admin --username <username>` from the local checkout to set a new password. |
| Browser cannot open the camera | Use localhost or HTTPS, grant camera permission, and check camera selection and OS privacy controls. Under WSL 2, use a browser with access to the host webcam. |
| Photo fails the quality check | Read the listed issues, adjust distance, lighting, or pose, and retake that view. |
| Model is unavailable | Run `visitrack doctor`, check the ML packages, and use **System** to download or verify the baseline weights. |
| Times differ from expectations | Check **Settings** for the reporting time zone. Reports use local day boundaries. |
| Port 8000 is occupied | Choose a free port, for example `visitrack serve --port 8080`. |

## Roadmap

| Item | Status | Next evidence needed |
| --- | --- | --- |
| Production calibration | In Progress | Webcam photos from consenting participants, and the error rates measured on them. |
| Deployment verification | In Progress | CUDA builds, macOS, and a hosted release run. |
| Multi-kiosk deployment | Planned | Confirm scope and requirements for shared job state, storage, and device authentication. |

Dates and release commitments are to be confirmed. See [Project progress](docs/PROGRESS.md).

## Contributing, licence, and acknowledgements

### Contributing

Run the relevant checks in [Testing](#testing) and describe the environment and evidence with a proposed change. Use synthetic or redacted examples in issue reports. See [Releasing](RELEASING.md) for the standalone release process.

### Licence

The project code is available under the [MIT licence](LICENSE). Third-party components, pretrained weights, and datasets are subject to their respective terms. See [Datasets](docs/DATASETS.md).

### Acknowledgements

The baseline uses the [facenet-pytorch implementation and weight release](https://github.com/timesler/facenet-pytorch/releases/tag/v2.2.9). The real-model tests use NASA portraits of [Eileen Collins](https://commons.wikimedia.org/wiki/File:Commander_Eileen_Collins_-_GPN-2000-001177.jpg) and [Kalpana Chawla](https://commons.wikimedia.org/wiki/File:Kalpana_Chawla,_NASA_photo_portrait_in_orange_suit.jpg), both in the public domain. The real-image smoke check used the NASA astronaut example distributed by [scikit-image](https://scikit-image.org/docs/stable/api/skimage.data.html#skimage.data.astronaut). Dataset sources and evaluation protocols are credited in [Datasets](docs/DATASETS.md).
