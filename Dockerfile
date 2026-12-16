# Stage 1: Build the React 3D Ocean Dashboard
FROM node:20-alpine AS frontend-builder
WORKDIR /frontend
COPY app/frontend/package*.json ./
RUN npm ci --no-audit --no-fund
COPY app/frontend/ ./
RUN npm run build

# Stage 2: FastAPI + PyTorch + YOLOv8 + OpenCV + ffmpeg
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=7860 \
    YOLO_CONFIG_DIR=/tmp/Ultralytics \
    MPLCONFIGDIR=/tmp/matplotlib

WORKDIR /app

# System libraries for OpenCV + ffmpeg for browser-compatible libx264 video
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    libgl1 \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt requirements-local.txt ./
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements-local.txt

COPY models/ ./models/
COPY scripts/ ./scripts/
COPY outputs/checkpoints/ ./outputs/checkpoints/
COPY app/backend/ ./app/backend/
COPY --from=frontend-builder /frontend/build ./app/frontend/build

RUN mkdir -p /tmp/Ultralytics /tmp/matplotlib && chmod -R 777 /tmp/Ultralytics /tmp/matplotlib

EXPOSE 7860

CMD ["uvicorn", "app.backend.main:app", "--host", "0.0.0.0", "--port", "7860"]
