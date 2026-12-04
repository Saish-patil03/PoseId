FROM python:3.11-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    libgomp1 \
    git \
    && rm -rf /var/lib/apt/lists/*

# Non-root UID 1000 required by Hugging Face Spaces
RUN useradd -m -u 1000 user

WORKDIR /app

# Install CPU-only PyTorch first to avoid multi-GB CUDA downloads on CPU Spaces
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir "numpy>=1.24.0,<2.0.0" && \
    pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu

COPY --chown=user:user requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt

COPY --chown=user:user . /app
RUN mkdir -p /app/data/registry /app/models /app/.ultralytics && \
    chown -R user:user /app

USER user

ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    PYTHONPATH=/app \
    YOLO_CONFIG_DIR=/app/.ultralytics \
    POSEID_CLOUD_MODE=1 \
    POSEID_POSE_MODEL=yolo11n-pose.pt \
    POSEID_IMGSZ=416 \
    POSEID_FACE_DET_SIZE=320

# Pre-bake YOLO11n-Pose, InsightFace buffalo_l, and OSNet-x1.0 ONNX for instant startup
RUN python -c "from ultralytics import YOLO; YOLO('yolo11n-pose.pt')" && \
    python -m src.identity_engine --download

EXPOSE 7860

CMD ["python", "web/server.py", "--host", "0.0.0.0", "--port", "7860", "--source", "cloud"]
