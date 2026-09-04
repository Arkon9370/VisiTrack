# VisiTrack

**A face-recognition attendance platform built around a modular CV pipeline (MTCNN + FaceNet), with a FastAPI/SQL backend and a Gradio web interface.**

**Status**: **Active Development**
- core authentication, attendance and quality-gating implemented
- backend pipelines, security hardening and broader-scale benchmarking ongoing.


---


## Overview

VisiTrack is a browser-based attendance system that authenticates people using their face instead of passwords. It runs as a single Python application with a *Gradio* web interface, so anyone on the local network can register, log in, and log out from their browser.

Rather than relying on a single enrollment photo, VisiTrack asks each new user to complete a *guided 7-photo registration flow*, capturing their face from multiple angles and under different conditions. Those photos are turned into embeddings and averaged into a single, more robust identity vector.

---
## How It Works

1. A webcam frame is captured in the browser and sent to the Python backend.
2. *MTCNN* finds the face in the frame and returns an aligned, cropped, `160×160` px image.
3. That crop is passed through *InceptionResnetV1* (a FaceNet-style backbone, pretrained on VGGFace2), producing a *512-dimensional embedding* vector that represents "what this face looks like" in a way that's easy to compare mathematically.
4. The embedding is *L2-normalized*, so its length is always 1 and only its *direction* carries identity information.
5. During login, the live embedding is compared against every stored user embedding using *cosine similarity*. The closest match is accepted if its similarity is at or above a configurable threshold (default `0.72`); otherwise the face is treated as unrecognized.

```
Webcam frame
     │
     ▼
MTCNN face detection + alignment  ->  160×160 aligned crop
     │
     ▼
InceptionResnetV1 (VGGFace2-pretrained)  ->  512-d embedding
     │
     ▼
L2 normalization
     │
     ▼
Cosine similarity vs. stored embeddings
     │
     ▼
similarity ≥ threshold ?  ->  LOGIN / LOGOUT event  ->  CSV log
                          ->  Rejected / "not recognized"
```

---


## Quality check

`core/quality.py` computes, per frame, and gates enrollment/recognition on:

- **Blur**: variance of a discrete Laplacian filter over the face crop (no OpenCV dependency just plain numpy convolution).
- **Brightness**: mean grayscale intensity.
- **Face size**: bounding-box area vs. frame area.
- **Pose**: a coarse geometric heuristic from 5-point landmarks (eye-line tilt for roll, nose offset from eye-midpoint for yaw) — explicitly *not* a learned head-pose model; pitch is not estimated from 5 points.
- **Detection confidence**: passed through from MTCNN.

---

## Liveness / anti-spoofing

`core/liveness.py::ChallengeResponseLiveness` issues a random challenge (turn left/right, look up/down) and checks that the estimated head pose actually moved that direction across a frame sequence.

---

## Model training

`training/` supports fine-tuning the FaceNet backbone with either:

- **`cross_entropy`** — the original project's approach (label-smoothed CE on a softmax head).
- **`arcface`** — additive angular margin loss (`training/losses.py`).

```bash
python -m training.train \
    --data_dir  /path/to/dataset \
    --output    data/facenet_finetuned.pth \
    --loss      arcface \
    --epochs    10 \
    --lr        5e-5
```

---

## Vector search

`core/matcher.py::EmbeddingIndex` abstracts 1:N search:

- **`BruteForceIndex:`** (default) The exact cosine search via one matrix-vector product. Real, tested, dependency-free and adequate for low hundreds of users
- **`FAISSIndex:`** `IndexFlatIP` (exact) wrapper
  ->  install `faiss-cpu` and run `evaluation/benchmark.py`

---

## Local setup

### Backend only (no face recognition, matches what's verified in CI)

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-backend.txt
cp .env.example .env
python -m scripts.create_admin --username admin --password 'change-me-please'
uvicorn backend.main:app --reload
# -> http://localhost:8000/docs
```

### Full stack, including face recognition

```bash
pip install -r requirements-ml.txt   # torch + facenet-pytorch, large download
uvicorn backend.main:app --reload
```

### For Gradio UI

```bash
pip install -r requirements.txt      # needs the ML stack
python app.py
# -> http://localhost:7860
```

---

## Docker

```bash
cp .env.example .env
docker compose up --build                 # backend (no ML stack) + postgres + redis
docker compose --profile ml up --build     # also builds the ML-enabled backend on :8001
```

---

## Limitations

- No React frontend; Gradio only.
- No encryption at rest, no rate limiting.
- Vector search is brute-force by default; fine for small scale, not benchmarked at larger scale.

---

