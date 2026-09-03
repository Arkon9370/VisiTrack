# VisiTrack backend image — CPU by default.
# The ML stack (torch/facenet-pytorch) is a separate build arg because it's
# large and not every deployment needs recognition endpoints active on
# every replica (e.g. a read-only dashboard API replica).
FROM python:3.11-slim AS base

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        libgl1 \
        libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements-backend.txt ./
RUN pip install --no-cache-dir -r requirements-backend.txt

ARG INSTALL_ML=false
COPY requirements-ml.txt ./
RUN if [ "$INSTALL_ML" = "true" ]; then pip install --no-cache-dir -r requirements-ml.txt; fi

COPY core ./core
COPY backend ./backend
COPY training ./training
COPY evaluation ./evaluation
COPY pyproject.toml ./

ENV VISITRACK_ENV=production \
    PYTHONUNBUFFERED=1 \
    VISITRACK_DATA_DIR=/app/data

RUN mkdir -p /app/data

EXPOSE 8000

CMD ["uvicorn", "backend.main:app", "--host", "0.0.0.0", "--port", "8000"]
