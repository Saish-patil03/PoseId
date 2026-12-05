---
title: PoseID Backend
emoji: 🛡️
colorFrom: green
colorTo: gray
sdk: docker
app_port: 7860
pinned: false
---

# PoseID — Real-Time Multi-Modal Person Identity Detection System

**PoseID** is a production-grade, 4-stage real-time computer vision system engineered for **near-zero False Acceptance Rate (FAR)** and sustained real-time FPS using **OpenCV, Ultralytics YOLO11-Pose, BoT-SORT tracking, InsightFace (ArcFace ResNet50), and OSNet Body Re-ID**.

Instead of matching raw, blurry, or side-profile face crops on every frame, PoseID gates recognition by skeletal pose geometry and focus sharpness, locks identities via sliding-window temporal voting, decouples ArcFace from per-frame tracking, and bridges temporary turns or brief re-entries with short-term Body Re-ID session memory.

---

## Architecture (4-Stage Pipeline)

```text
Video / RTSP / Webcam
   │
   ▼
[Stage 1] Threaded Capture & Perception (src/perception.py)
   │  • Latest-frame drop-stale queue (zero latency drift on live feeds)
   │  • Ultralytics yolo11s-pose + BoT-SORT (persist=True) -> bbox, track_id, 17 COCO keypoints
   ▼
[Stage 2] Pose-Guided Quality Gate (src/quality_gate.py)
   │  • Roll-invariant Head Yaw / Frontality score from nose/eyes/ears
   │  • Variance of Laplacian sharpness on face ROI
   │  • Resolution gate (>= 64x64 px default)
   ▼
[Stage 3] Multi-Modal Identity Engine (src/identity_engine.py)
   │  • Primary: InsightFace buffalo_l (SCRFD + 5-pt affine norm_crop + ArcFace 512-D)
   │  • Secondary: OSNet (osnet_x1_0 ONNX, or ResNet50-ReID fallback) 512-D body appearance
   │  • Decoupled Scheduler: ArcFace runs on new tracks + every N=20 frames on locked tracks
   ▼
[Stage 4] Anti-False-Positive Matcher & Vector Store (src/matcher.py, src/registry.py)
      • SQLite + FAISS IndexFlatIP (with normalized NumPy fallback), embeddings only
      • Dual-Check Rule: sim_1 >= face_threshold (0.55) AND (sim_1 - sim_2) >= margin_delta (0.08)
      • Landmark-anchored face ownership + 1-to-1 co-visible identity exclusivity per frame
      • Temporal Hysteresis: 3/5 sliding-window votes to lock, 4/5 @ higher sim to overwrite (plus fast revocation on track takeover)
      • Session Body Re-ID (`>= 0.76`) bridges turns/re-entries without overriding frontal rejections or duplicating visible identities
```

---

## Project Structure

```text
PoseID/
├── config.yaml               # Thresholds, model paths, device & scheduler settings
├── requirements.txt
├── README.md
├── enroll.py                 # CLI enrollment (guided webcam + batch folder/video)
├── run.py                    # Native OpenCV real-time inference runner
├── evaluate.py               # Accuracy, F1, FAR/FRR threshold sweep & latency benchmark
├── src/
│   ├── __init__.py           # PoseIDPipeline orchestrator & package exports
│   ├── config.py             # Pydantic config loader & CUDA/MPS/CoreML auto-detection
│   ├── perception.py         # Threaded capture + YOLO-Pose + BoT-SORT
│   ├── quality_gate.py       # Head yaw, Laplacian blur, ROI size gates
│   ├── identity_engine.py    # InsightFace ArcFace + OSNet Re-ID (+ auto download/export)
│   ├── matcher.py            # Dual-check cosine+margin, temporal voting, Re-ID cache
│   ├── registry.py           # SQLite + FAISS/NumPy multi-angle embedding store
│   └── visualizer.py         # Color-coded OpenCV HUD & 17-point skeleton renderer
└── web/
    ├── server.py             # FastAPI backend, MJPEG stream, WebSocket & enrollment API
    └── static/               # Dark-mode dashboard (HTML/CSS/JS)
```

---

## Setup & Model Preparation

### 1. Create Environment & Install Dependencies
Python 3.9+ is supported. Pin `numpy<2.0` first to avoid ABI mismatches with InsightFace and ONNX Runtime:

```bash
cd PoseID
python3 -m venv .venv
source .venv/bin/activate

pip install --upgrade pip
pip install "numpy>=1.24.0,<2.0.0"
pip install -r requirements.txt
```

> **NVIDIA CUDA systems:** Replace `onnxruntime` with `onnxruntime-gpu` after installing `requirements.txt` for `CUDAExecutionProvider`.  
> **Apple Silicon (M1–M4):** PyTorch automatically uses `mps`, and ONNX Runtime uses `CoreMLExecutionProvider` with graceful CPU fallback.

### 2. Pre-Download Models
- **YOLO-Pose (`yolo11s-pose.pt`)**: Downloaded automatically by Ultralytics on first run.
- **InsightFace (`buffalo_l`)**: Downloaded automatically to `~/.insightface/models/buffalo_l` on first run.
- **OSNet (`osnet_x1_0.onnx`)**: Run the built-in model setup helper to download official `kaiyangzhou/osnet` weights from Hugging Face and export `models/osnet_x1_0.onnx`:

```bash
python3 -m src.identity_engine --download
```

If offline and OSNet weights are absent, Stage 3 automatically exports and uses a lightweight `ResNet50-ReID` ONNX fallback (`models/resnet50_reid.onnx`).

---

## Enrollment (`enroll.py`)

Enroll multi-angle embeddings (raw images are never stored in the registry):

### Mode 1 — Guided Live Webcam Capture
Prompts you interactively through `Center -> Slight Left -> Slight Right -> Slight Up/Down`, filtering blurry or extreme side-profile frames automatically and saving 10–15 diverse embeddings:

```bash
python3 enroll.py --mode webcam --name "Alice" --samples 12
```

### Mode 2 — Batch Folder / Video Import
Import a single person folder (images and/or `.mp4` clips):

```bash
python3 enroll.py --mode folder --name "Alice" --input data/enroll/Alice
```

Or batch-import an entire directory tree (`data/enroll/<person_name>/*`):

```bash
python3 enroll.py --batch-root data/enroll
```

### Registry Management & Conflict Detection
Duplicate/near-match conflicts (`cosine >= 0.65`) trigger a warning and require confirmation (or `--force`):

```bash
python3 enroll.py --list
python3 enroll.py --delete "Alice"
```

---

## Running Real-Time Inference

### 1. High-FPS Native OpenCV Runner (`run.py`)
```bash
# Default webcam (0)
python3 run.py

# RTSP stream or local video file
python3 run.py --source "rtsp://user:pass@192.168.1.50:554/stream1"
python3 run.py --source sample_office.mp4 --save-video output_annotated.mp4
```

**Hotkeys:**
- `k` — Toggle 17-keypoint skeletal overlay
- `d` — Toggle per-person debug metrics (yaw°, Laplacian blur, ROI dimensions, 5-pt landmarks)
- `e` — Quick-enroll the current face in-window (type name + `Enter`)
- `q` — Quit cleanly

### 2. FastAPI Dark-Mode Web Dashboard (`web/server.py`)
```bash
python3 -m web.server --source 0 --port 8000
```
Open `http://localhost:8000` in your browser for:
- Live MJPEG video stream & WebSocket telemetry HUD
- Live sliders for `face_threshold`, `margin_delta`, and `reid_threshold`
- Real-time detection log (`[FACE]`, `[RE-ID]`, `[TRACK]`, and `#FF2A4D` Unknown alerts)
- **Browser Enrollment Panel** (EXIF-safe multi-image **Upload & Enroll** or solo **Capture Live**, conflict resolution, and Delete)

---

## Evaluation & Threshold Calibration (`evaluate.py`)

Sweep thresholds from `0.35` to `0.75` to find your optimal **0% FAR** operating point and measure per-stage latency:

```bash
# Labeled folder (<test_dir>/<person_name>/*.jpg; put impostors in <test_dir>/unknown/)
python3 evaluate.py --test-dir data/eval --output-json reports/calibration.json

# Annotated video benchmark (full 4-stage pipeline latency + accuracy)
python3 evaluate.py --video data/test_walkthrough.mp4 --annotations data/test_walkthrough.json
```

**Annotation JSON format for `--annotations`:**
```json
{
  "segments": [
    {"start_frame": 0, "end_frame": 150, "person": "Alice", "bbox": [310, 90, 560, 680]}
  ],
  "frames": {
    "151": [{"person": "Unknown", "bbox": [640, 110, 880, 670]}]
  }
}
```

---

## Low-Heat Laptop Mode & Cloud Offloading

To minimize thermal load on fanless laptops (e.g., MacBook Air):
- `src/identity_engine.py` loads only InsightFace `detection` + `recognition` (`allowed_modules=["detection", "recognition"]`), skipping unused 3D/2D/genderage networks.
- `config.yaml` defaults `web.target_fps: 15.0` to pace inference and avoid 100% continuous GPU/CPU utilization.
- For an even lighter local footprint, switch `config.yaml`:
  - `perception.pose_model: "yolo11n-pose.pt"` (nano pose model)
  - `perception.imgsz: 480`
  - `source.width: 640`, `source.height: 480`
- **Free T4 GPU Backend (Google Colab + Vercel):** Open [colab_backend.ipynb](https://colab.research.google.com/github/Saish-patil03/PoseId/blob/main/colab_backend.ipynb) in Google Colab (`Runtime -> Change runtime type -> T4 GPU`), click **Run all**, and click the green **Open PoseID Dashboard (Connected to T4 GPU)** button printed under Cell 2 (auto-selects `cloudflared`, `localhost.run`, `Pinggy`, or optional `NGROK_AUTHTOKEN`).
- **Remote GPU Offloading (Vercel + Modal):** GitHub stores the source code only. To keep all heavy ML inference off your laptop:
  1. **Deploy the GPU Backend to Modal:**
     ```bash
     pip install modal
     modal setup
     modal deploy modal_app.py
     ```
     Copy the deployed Modal URL (e.g. `https://<user>--poseid-backend-fastapi-app.modal.run`).
  2. **Deploy the Frontend to Vercel:** Import the GitHub repo in Vercel (uses `vercel.json`).
  3. **Connect:** Open your Vercel URL, paste your backend URL into the **Backend API URL** field in the top bar (or append `?api=https://...`), click **Connect**, and toggle **Browser Cam** to stream your laptop webcam to the GPU backend!
