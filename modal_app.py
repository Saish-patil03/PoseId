"""Modal GPU deployment entrypoint for the PoseID FastAPI backend."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import modal

APP_NAME = "poseid-backend"
ROOT = Path(__file__).resolve().parent

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("libgl1", "libglib2.0-0", "libgomp1")
    .pip_install(
        "numpy>=1.24.0,<2.0.0",
        "opencv-python-headless>=4.8.0,<4.11.0",
        "torch>=2.1.0",
        "torchvision>=0.16.0",
        "ultralytics>=8.3.0",
        "lap>=0.5.12",
        "insightface==1.0.1",
        "onnx>=1.15.0,<1.18.0",
        "onnxruntime>=1.17.0",
        "faiss-cpu>=1.7.4",
        "pydantic>=2.5.0,<3.0.0",
        "PyYAML>=6.0.1",
        "huggingface-hub>=0.20.0",
        "Pillow>=10.0.0",
        "fastapi[standard]>=0.110.0",
        "uvicorn>=0.27.0",
        "python-multipart>=0.0.9",
        "websockets>=12.0",
    )
    .env({
        "POSEID_CLOUD_MODE": "1",
        "PYTHONPATH": "/app",
        "POSEID_POSE_MODEL": "yolo11n-pose.pt",
        "POSEID_IMGSZ": "416",
        "POSEID_FACE_DET_SIZE": "320",
    })
    .add_local_dir(str(ROOT / "src"), "/app/src")
    .add_local_dir(str(ROOT / "web"), "/app/web")
    .add_local_file(str(ROOT / "enroll.py"), "/app/enroll.py")
    .add_local_file(str(ROOT / "config.yaml"), "/app/config.yaml")
)

app = modal.App(APP_NAME, image=image)

data_vol = modal.Volume.from_name("poseid-data", create_if_missing=True)
models_vol = modal.Volume.from_name("poseid-models", create_if_missing=True)
insightface_vol = modal.Volume.from_name("poseid-insightface", create_if_missing=True)


_GPU = os.environ.get("POSEID_MODAL_GPU") or None


@app.function(
    gpu=_GPU,
    cpu=4.0,
    memory=4096,
    volumes={
        "/app/data": data_vol,
        "/app/models": models_vol,
        "/root/.insightface": insightface_vol,
    },
    scaledown_window=180,
)
@modal.asgi_app()
def fastapi_app():
    os.chdir("/app")
    if "/app" not in sys.path:
        sys.path.insert(0, "/app")

    from src.config import load_config
    from web.server import create_app

    cfg = load_config(Path("/app/config.yaml"))
    return create_app(cfg=cfg, source_override="cloud", on_registry_mutation=data_vol.commit)
