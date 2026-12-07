# Multi-stage rootless Podman / Docker compatible Containerfile
FROM docker.io/library/node:22-slim AS frontend-builder
WORKDIR /web
COPY frontend/package*.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

FROM docker.io/library/python:3.12-slim AS backend-builder
WORKDIR /build
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libheif-dev \
    && rm -rf /var/lib/apt/lists/*
COPY pyproject.toml README.md ./
COPY app/ ./app/
RUN python -m venv /opt/venv \
    && /opt/venv/bin/pip install --no-cache-dir --upgrade pip \
    && /opt/venv/bin/pip install --no-cache-dir .

FROM docker.io/library/python:3.12-slim AS runtime
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HOME="/tmp" \
    PATH="/opt/venv/bin:$PATH" \
    STORAGE_DIR="/data/storage" \
    MODELS_DIR="/app/models" \
    QUEUE_MODE="inline" \
    DEVICE="auto" \
    INPAINT_BACKEND="auto" \
    PAGE_CONCURRENCY="2"

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    libgomp1 \
    libheif1 \
    curl \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 10001 --gid 0 appuser

WORKDIR /app
COPY --from=backend-builder /opt/venv /opt/venv
COPY app/ ./app/
COPY scripts/ ./scripts/
COPY --from=frontend-builder /web/dist ./frontend/dist

# Group-0 writable layout supports both fixed non-root UID 10001 and rootless Podman --userns=keep-id
RUN mkdir -p /data/storage /app/models \
    && chown -R 10001:0 /app /data /home/appuser \
    && chmod -R g=u /app /data /home/appuser

USER 10001:0
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD curl -fsS http://127.0.0.1:8000/health || exit 1

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
