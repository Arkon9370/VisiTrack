FROM node:22.22.1-bookworm-slim@sha256:4f77a690f2f8946ab16fe1e791a3ac0667ae1c3575c3e4d0d4589e9ed5bfaf3d AS frontend
WORKDIR /build/frontend
COPY frontend/package.json frontend/package-lock.json ./
RUN npm install --global npm@9.2.0 --no-audit --no-fund && npm ci --no-audit --no-fund
COPY frontend/index.html frontend/tsconfig.json frontend/vite.config.ts ./
COPY frontend/src/ src/
RUN npm run build

FROM python:3.11.18-slim-bookworm@sha256:ef56ae98435cc40d8a27020b0b32a9941515acd5840f0fba34858bb34dd362d1
ARG TARGETARCH
ARG TORCH_VARIANT=cpu
ARG APP_UID=10001
ARG APP_GID=10001

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    VISITRACK_DATA_DIR=/data \
    VISITRACK_ENV=production \
    DEVICE=cpu

WORKDIR /app
COPY requirements-backend.txt requirements-ml.txt ./
COPY docker/constraints.txt /tmp/visitrack-constraints.txt
RUN set -eu; \
    case "$TORCH_VARIANT:$TARGETARCH" in \
        cpu:amd64|cu121:amd64) \
            pip install --no-cache-dir --no-deps --only-binary=:all: \
                --index-url "https://download.pytorch.org/whl/$TORCH_VARIANT" \
                "torch==2.2.2+$TORCH_VARIANT" "torchvision==0.17.2+$TORCH_VARIANT" ;; \
        cpu:arm64) : ;; \
        *) echo "Unsupported PyTorch build: $TORCH_VARIANT on $TARGETARCH" >&2; exit 1 ;; \
    esac; \
    pip install --no-cache-dir --only-binary=:all: -c /tmp/visitrack-constraints.txt \
        -r requirements-backend.txt -r requirements-ml.txt; \
    pip check

RUN groupadd --gid "$APP_GID" visitrack && \
    useradd --uid "$APP_UID" --gid "$APP_GID" --create-home visitrack && \
    install -d -m 0750 -o visitrack -g visitrack /data

COPY backend/ backend/
COPY core/ core/
COPY evaluation/ evaluation/
COPY training/ training/
COPY visitrack/ visitrack/
COPY scripts/__init__.py scripts/create_admin.py scripts/migrate_legacy.py scripts/
COPY --from=frontend /build/frontend/dist/ frontend/dist/

USER visitrack
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD ["python", "-c", "from urllib.request import urlopen; assert urlopen('http://127.0.0.1:8000/api/v1/health', timeout=3).status == 200"]
CMD ["python", "-m", "uvicorn", "backend.main:app", "--host", "0.0.0.0", "--port", "8000", "--ws-max-size", "5242880", "--no-proxy-headers"]
