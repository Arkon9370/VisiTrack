FROM node:22-bookworm-slim AS frontend
WORKDIR /src/frontend
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY frontend/ ./
RUN npm run build

FROM python:3.11-slim-bookworm
ARG INSTALL_ML=true
WORKDIR /app
COPY requirements*.txt ./
RUN pip install --no-cache-dir -r requirements-backend.txt && \
    if [ "$INSTALL_ML" = "true" ]; then \
      pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu "torch==2.2.2" "torchvision==0.17.2" && \
      pip install --no-cache-dir -r requirements-ml.txt; \
    fi
COPY backend backend
COPY core core
COPY evaluation evaluation
COPY training training
COPY visitrack visitrack
COPY scripts scripts
COPY --from=frontend /src/frontend/dist frontend/dist
ENV VISITRACK_DATA_DIR=/data
ENV VISITRACK_ENV=production
VOLUME ["/data"]
EXPOSE 8000
# Only publish this container's port to loopback on the host.
CMD ["python", "-m", "uvicorn", "backend.main:app", "--host", "0.0.0.0", "--port", "8000", "--ws-max-size", "5242880", "--no-proxy-headers"]
