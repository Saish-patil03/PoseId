"""PoseID FastAPI Backend — MJPEG Stream, WebSocket Telemetry & Enrollment API."""

from __future__ import annotations

import argparse
import asyncio
import base64
import logging
import os
import sys
import threading
import time
from collections import deque
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Deque, Dict, List, Optional, Tuple

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import cv2
import numpy as np
import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from enroll import extract_clean_face_from_image
from src import (
    STATE_LOCKED,
    STATE_UNKNOWN,
    PoseIDConfig,
    PoseIDPipeline,
    PoseIDVisualizer,
    ThreadedVideoCapture,
    bbox_iou,
    load_config,
)

logger = logging.getLogger("poseid.web")

STATIC_DIR = Path(__file__).resolve().parent / "static"


class ConfigPatchRequest(BaseModel):
    face_threshold: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    margin_delta: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    reid_threshold: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    show_skeleton: Optional[bool] = None
    show_debug: Optional[bool] = None


class SourceSwitchRequest(BaseModel):
    source: str = Field(..., min_length=1)


class SnapshotEnrollRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=64)
    force: bool = False


class PoseIDWebService:
    """Thread-safe controller bridging the 4-stage CV loop with FastAPI endpoints."""

    def __init__(
        self,
        cfg: PoseIDConfig,
        source_override: Optional[str] = None,
        on_registry_mutation: Optional[Callable[[], None]] = None,
    ) -> None:
        self.cfg = cfg
        self.source_override = source_override
        self.on_registry_mutation = on_registry_mutation
        self.cloud_mode = (
            os.environ.get("POSEID_CLOUD_MODE", "0") == "1"
            or (source_override is not None and str(source_override).strip().lower() == "cloud")
        )
        self.pipeline = PoseIDPipeline(cfg)
        self.visualizer = PoseIDVisualizer(
            show_skeleton=cfg.visualization.show_skeleton,
            show_debug=cfg.visualization.show_debug,
            keypoint_conf=cfg.quality_gate.min_keypoint_conf,
        )

        self._cap: Optional[ThreadedVideoCapture] = None
        self._stop_event = threading.Event()
        self._worker: Optional[threading.Thread] = None
        self._infer_lock = threading.Lock()
        self._external_frame_idx = 0

        self._frame_cond = threading.Condition()
        init_msg = (
            "Cloud GPU Ready | Enable Browser Cam or switch RTSP source."
            if self.cloud_mode
            else "Initializing PoseID pipeline..."
        )
        self._latest_jpeg: bytes = self._encode_placeholder(init_msg)
        self._latest_raw_frame: Optional[np.ndarray] = None
        self._frame_seq: int = 0

        self._state_lock = threading.RLock()
        self._latest_telemetry: Dict[str, Any] = {
            "fps": 0.0,
            "capture_ms": 0.0,
            "pose_ms": 0.0,
            "gate_ms": 0.0,
            "face_ms": 0.0,
            "reid_ms": 0.0,
            "total_ms": 0.0,
            "active_tracks": 0,
            "locked_count": 0,
            "verifying_count": 0,
            "unknown_count": 0,
            "device": self.pipeline.perception.device,
            "reid_backbone": self.pipeline.identity_engine.reid_backbone_name,
            "registry_backend": self.pipeline.registry.backend_name,
            "source": str(source_override if source_override is not None else cfg.source.input),
        }
        self._latest_tracks: List[Dict[str, Any]] = []
        self._events: Deque[Dict[str, Any]] = deque(maxlen=cfg.web.max_event_log)
        self._event_seq: int = 0
        self._last_track_alert_ts: Dict[Tuple[int, str, str], float] = {}

    def _encode_jpeg(self, img: np.ndarray) -> bytes:
        ok, buf = cv2.imencode(
            ".jpg",
            img,
            [int(cv2.IMWRITE_JPEG_QUALITY), int(self.cfg.web.jpeg_quality)],
        )
        return buf.tobytes() if ok else b""

    def _encode_placeholder(self, message: str) -> bytes:
        canvas = np.full((540, 960, 3), (16, 12, 11), dtype=np.uint8)
        cv2.putText(canvas, "PoseID  |  Multi-Modal Identity Stream", (48, 240), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (240, 244, 248), 2, cv2.LINE_AA)
        cv2.putText(canvas, message, (48, 286), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (160, 170, 185), 1, cv2.LINE_AA)
        return self._encode_jpeg(canvas)

    def start(self) -> None:
        self._stop_event.clear()
        if not self.cloud_mode:
            self._cap = ThreadedVideoCapture(self.cfg.source, source_override=self.source_override).start()
            self._worker = threading.Thread(target=self._inference_loop, name="PoseID-WebLoop", daemon=True)
            self._worker.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._worker is not None:
            self._worker.join(timeout=3.0)
            self._worker = None
        if self._cap is not None:
            self._cap.stop()
            self._cap = None
        with self._frame_cond:
            self._frame_cond.notify_all()

    def switch_source(self, new_source: str) -> str:
        """Hot-swap active camera/RTSP/video source."""
        with self._state_lock:
            old_cap = self._cap
            self._cap = None
        if old_cap is not None:
            old_cap.stop()

        self.pipeline.reset()
        self.source_override = new_source.strip()
        new_cap = ThreadedVideoCapture(self.cfg.source, source_override=self.source_override).start()
        with self._state_lock:
            self.cloud_mode = False
            self._cap = new_cap
            self._latest_telemetry["source"] = str(new_cap.source)
        if self._worker is None or not self._worker.is_alive():
            self._worker = threading.Thread(target=self._inference_loop, name="PoseID-WebLoop", daemon=True)
            self._worker.start()
        self._emit_event("SYSTEM", f"Switched video source to {new_cap.source!r}", modality="[SYS]")
        return str(new_cap.source)

    def _emit_event(
        self,
        kind: str,
        message: str,
        person: Optional[str] = None,
        track_id: Optional[int] = None,
        confidence: Optional[float] = None,
        modality: str = "",
    ) -> None:
        now_iso = datetime.now(timezone.utc).strftime("%H:%M:%S")
        with self._state_lock:
            self._event_seq += 1
            self._events.appendleft(
                {
                    "seq": self._event_seq,
                    "timestamp": now_iso,
                    "kind": kind,
                    "person": person,
                    "track_id": track_id,
                    "confidence": round(confidence, 3) if confidence is not None else None,
                    "modality": modality,
                    "message": message,
                }
            )

    def process_and_publish_frame(
        self,
        frame: np.ndarray,
        frame_idx: int,
        timestamp: float,
        capture_ms: float = 0.0,
        source_label: str = "stream",
        encode_image: bool = True,
    ) -> Tuple[bytes, Dict[str, Any], List[Dict[str, Any]]]:
        """Run 4-stage pipeline, optionally render annotations, and update telemetry/events."""
        with self._infer_lock:
            step = self.pipeline.process_frame(
                frame=frame,
                frame_idx=frame_idx,
                timestamp=timestamp,
                capture_ms=capture_ms,
            )

        jpeg = b""
        if encode_image:
            annotated = self.visualizer.render(
                frame=step.frame,
                tracks=step.tracks,
                decisions=step.decisions,
                telemetry=step.telemetry,
                show_hotkeys=False,
            )
            jpeg = self._encode_jpeg(annotated)

        img_h, img_w = frame.shape[:2]
        inv_w = 1.0 / max(float(img_w), 1.0)
        inv_h = 1.0 / max(float(img_h), 1.0)

        now_wall = time.time()
        track_payload: List[Dict[str, Any]] = []
        for trk in step.tracks:
            dec = step.decisions.get(trk.track_id)
            if dec is None:
                continue

            bx1, by1, bx2, by2 = [float(v) for v in trk.bbox]
            norm_box = [
                round(bx1 * inv_w, 4),
                round(by1 * inv_h, 4),
                round(bx2 * inv_w, 4),
                round(by2 * inv_h, 4),
            ]
            norm_kpts = [
                [round(float(k[0]) * inv_w, 4), round(float(k[1]) * inv_h, 4), round(float(k[2]), 2)]
                for k in trk.keypoints
            ]
            norm_face = None
            if dec.face_bbox is not None:
                fx1, fy1, fx2, fy2 = dec.face_bbox
                norm_face = [round(fx1 * inv_w, 4), round(fy1 * inv_h, 4), round(fx2 * inv_w, 4), round(fy2 * inv_h, 4)]
            elif dec.quality is not None and dec.quality.face_roi is not None:
                fx1, fy1, fx2, fy2 = dec.quality.face_roi
                norm_face = [round(fx1 * inv_w, 4), round(fy1 * inv_h, 4), round(fx2 * inv_w, 4), round(fy2 * inv_h, 4)]

            track_payload.append(
                {
                    "track_id": dec.track_id,
                    "state": dec.state,
                    "label": dec.label,
                    "confidence": round(dec.confidence, 3),
                    "modality": dec.modality,
                    "votes": f"{dec.votes_for_label}/{dec.window_size}",
                    "bbox": norm_box,
                    "keypoints": norm_kpts,
                    "face_bbox": norm_face,
                    "yaw_deg": round(dec.quality.estimated_yaw_deg, 1) if dec.quality else None,
                    "sharpness": round(dec.quality.sharpness, 1) if dec.quality else None,
                    "gate_passed": dec.quality.passed if dec.quality else None,
                    "gate_reason": dec.quality.rejection_reason if dec.quality else None,
                }
            )

            if dec.state in (STATE_LOCKED, STATE_UNKNOWN):
                alert_key = (dec.track_id, dec.state, dec.label)
                last_ts = self._last_track_alert_ts.get(alert_key, 0.0)
                if dec.state_changed or (now_wall - last_ts) >= 8.0:
                    self._last_track_alert_ts[alert_key] = now_wall
                    if dec.state == STATE_UNKNOWN:
                        self._emit_event(
                            kind="UNKNOWN",
                            message=f"Unknown person detected on track #{dec.track_id}",
                            person="Unknown",
                            track_id=dec.track_id,
                            confidence=dec.confidence,
                            modality=dec.modality,
                        )
                    else:
                        self._emit_event(
                            kind="LOCKED",
                            message=f"Verified {dec.label} on track #{dec.track_id} ({dec.confidence:.2f})",
                            person=dec.label,
                            track_id=dec.track_id,
                            confidence=dec.confidence,
                            modality=dec.modality,
                        )

        t = step.telemetry
        telemetry_dict: Dict[str, Any] = {
            "fps": round(t.fps, 1),
            "capture_ms": round(t.capture_ms, 2),
            "pose_ms": round(t.pose_ms, 2),
            "gate_ms": round(t.gate_ms, 2),
            "face_ms": round(t.face_ms, 2),
            "reid_ms": round(t.reid_ms, 2),
            "total_ms": round(t.total_ms, 2),
            "active_tracks": t.active_tracks,
            "locked_count": t.locked_count,
            "verifying_count": t.verifying_count,
            "unknown_count": t.unknown_count,
            "device": t.device,
            "reid_backbone": t.reid_backbone,
            "registry_backend": self.pipeline.registry.backend_name,
            "source": source_label,
        }

        with self._state_lock:
            self._latest_raw_frame = frame.copy()
            self._latest_tracks = track_payload
            self._latest_telemetry = telemetry_dict

        if encode_image:
            with self._frame_cond:
                self._latest_jpeg = jpeg
                self._frame_seq += 1
                self._frame_cond.notify_all()

        return jpeg, telemetry_dict, track_payload

    def process_external_jpeg(self, raw_jpeg: bytes, include_image: bool = True) -> Optional[Dict[str, Any]]:
        """Decode client-sent JPEG frame (e.g. browser webcam -> Modal) and return predictions."""
        arr = np.frombuffer(raw_jpeg, dtype=np.uint8)
        frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if frame is None:
            return None
        with self._state_lock:
            self._external_frame_idx += 1
            f_idx = self._external_frame_idx
            prev_seq = self._event_seq

        jpeg, telemetry, tracks = self.process_and_publish_frame(
            frame=frame,
            frame_idx=f_idx,
            timestamp=time.time(),
            capture_ms=0.0,
            source_label="browser_cam",
            encode_image=include_image,
        )
        with self._state_lock:
            new_events = [ev for ev in self._events if ev["seq"] > prev_seq]
            latest_seq = self._event_seq
        payload: Dict[str, Any] = {
            "telemetry": telemetry,
            "tracks": tracks,
            "events": new_events,
            "latest_event_seq": latest_seq,
        }
        if include_image:
            payload["image_b64"] = base64.b64encode(jpeg).decode("ascii")
        return payload

    def _inference_loop(self) -> None:
        while not self._stop_event.is_set():
            cap = self._cap
            if cap is None:
                time.sleep(0.05)
                continue

            pkt = cap.read(timeout_sec=0.35)
            if pkt is None:
                if cap.eof:
                    msg = f"End of file ({cap.source}). Switch source to replay or stream live."
                    jpeg = self._encode_placeholder(msg)
                    with self._frame_cond:
                        self._latest_jpeg = jpeg
                        self._frame_seq += 1
                        self._frame_cond.notify_all()
                    time.sleep(0.5)
                elif cap.last_error:
                    jpeg = self._encode_placeholder(cap.last_error)
                    with self._frame_cond:
                        self._latest_jpeg = jpeg
                        self._frame_seq += 1
                        self._frame_cond.notify_all()
                    time.sleep(0.25)
                continue

            self.process_and_publish_frame(
                frame=pkt.frame,
                frame_idx=pkt.frame_idx,
                timestamp=pkt.timestamp,
                capture_ms=pkt.capture_ms,
                source_label=str(cap.source),
            )

            target_fps = float(self.cfg.web.target_fps)
            if target_fps > 0.0:
                min_period = 1.0 / target_fps
                elapsed = time.time() - pkt.timestamp
                if elapsed < min_period:
                    time.sleep(min(min_period - elapsed, 0.2))

    def get_snapshot_state(self, since_event_seq: int = 0) -> Dict[str, Any]:
        with self._state_lock:
            new_events = [ev for ev in self._events if ev["seq"] > since_event_seq]
            return {
                "telemetry": dict(self._latest_telemetry),
                "tracks": list(self._latest_tracks),
                "events": new_events,
                "latest_event_seq": self._event_seq,
                "config": self.get_runtime_config(),
            }

    def get_runtime_config(self) -> Dict[str, Any]:
        return {
            "face_threshold": round(self.pipeline.matcher.cfg.face_threshold, 3),
            "margin_delta": round(self.pipeline.matcher.cfg.margin_delta, 3),
            "reid_threshold": round(self.pipeline.matcher.cfg.reid_threshold, 3),
            "show_skeleton": self.visualizer.show_skeleton,
            "show_debug": self.visualizer.show_debug,
        }

    def update_runtime_config(self, patch: ConfigPatchRequest) -> Dict[str, Any]:
        self.pipeline.matcher.update_thresholds(
            face_threshold=patch.face_threshold,
            margin_delta=patch.margin_delta,
            reid_threshold=patch.reid_threshold,
        )
        if patch.show_skeleton is not None:
            self.visualizer.show_skeleton = patch.show_skeleton
        if patch.show_debug is not None:
            self.visualizer.show_debug = patch.show_debug
        return self.get_runtime_config()

    def count_clean_faces_in_frame(self, frame: np.ndarray) -> int:
        """Count distinct clean frontal faces visible in a frame before live snapshot enrollment."""
        with self._infer_lock:
            persons = self.pipeline.perception.detect_single(frame)
            clean_boxes: List[Tuple[int, int, int, int]] = []
            for person in persons:
                q_res = self.pipeline.quality_gate.evaluate(frame, person.bbox, person.keypoints)
                if not q_res.passed:
                    continue
                face_res = self.pipeline.identity_engine.extract_face_embedding(
                    frame,
                    head_crop_roi=q_res.head_crop_roi,
                    quality_gate=self.pipeline.quality_gate,
                    expected_anchors=q_res.face_anchors,
                )
                if face_res is None:
                    continue
                if not any(bbox_iou(face_res.face_bbox, existing) >= 0.35 for existing in clean_boxes):
                    clean_boxes.append(face_res.face_bbox)
            return len(clean_boxes)

    def enroll_images(
        self,
        name: str,
        images: List[np.ndarray],
        force: bool = False,
        tag: str = "web_upload",
    ) -> Tuple[int, Dict[str, Any]]:
        """Run Quality Gate + ArcFace extraction on uploaded/captured images and register."""
        clean_name = name.strip()
        if not clean_name:
            raise HTTPException(status_code=400, detail="Person name cannot be empty.")

        embs: List[np.ndarray] = []
        quals: List[float] = []
        tags: List[str] = []
        rejections: List[str] = []
        upload_mode = tag == "web_upload"

        with self._infer_lock:
            for img in images:
                face_res, q_res = extract_clean_face_from_image(
                    img,
                    quality_gate=self.pipeline.quality_gate,
                    identity_engine=self.pipeline.identity_engine,
                    perception=self.pipeline.perception,
                    upload_mode=upload_mode,
                )
                if face_res is None:
                    reason = q_res.rejection_reason if (q_res and q_res.rejection_reason) else "no_clean_face"
                    rejections.append(reason)
                    continue
                embs.append(face_res.embedding)
                quals.append(q_res.quality_score if q_res else 1.0)
                tags.append(tag)

        if not embs:
            reason_summary = ", ".join(sorted(set(rejections))) if rejections else "no_face_detected"
            return 422, {
                "detail": f"No clean faces passed Quality Gate ({reason_summary}).",
                "rejected_reasons": rejections,
            }

        emb_mat = np.stack(embs, axis=0)
        conflicts = self.pipeline.registry.check_conflicts(emb_mat, exclude_name=clean_name)
        if conflicts and not force:
            return 409, {
                "detail": f"Identity conflict: similar to existing '{conflicts[0].name}' ({conflicts[0].similarity:.3f}).",
                "conflicts": [
                    {"person_id": c.person_id, "name": c.name, "similarity": round(c.similarity, 4)}
                    for c in conflicts
                ],
                "accepted_count": len(embs),
                "rejected_count": len(rejections),
            }

        summary = self.pipeline.registry.register_person(
            name=clean_name,
            embeddings=emb_mat,
            angle_tags=tags,
            quality_scores=quals,
            append_if_exists=True,
        )
        self.pipeline.matcher.reset_unknown_tracks()
        if self.on_registry_mutation is not None:
            try:
                self.on_registry_mutation()
            except Exception as exc:
                logger.warning("Registry persistence hook warning: %s", exc)
        self._emit_event(
            kind="REGISTRY",
            message=f"Enrolled '{summary.name}' (+{len(embs)} samples, total={summary.sample_count})",
            person=summary.name,
            modality="[REG]",
        )
        return 200, {
            "person": {
                "person_id": summary.person_id,
                "name": summary.name,
                "sample_count": summary.sample_count,
                "created_at": summary.created_at,
            },
            "accepted_count": len(embs),
            "rejected_count": len(rejections),
            "rejected_reasons": rejections,
        }


def create_app(
    cfg: Optional[PoseIDConfig] = None,
    source_override: Optional[str] = None,
    on_registry_mutation: Optional[Callable[[], None]] = None,
) -> FastAPI:
    """Application factory creating FastAPI app with managed PoseID lifecycle."""
    loaded_cfg = cfg or load_config()
    service = PoseIDWebService(
        loaded_cfg,
        source_override=source_override,
        on_registry_mutation=on_registry_mutation,
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        service.start()
        try:
            yield
        finally:
            service.stop()

    app = FastAPI(title="PoseID Dashboard API", version="1.0.0", lifespan=lifespan)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.state.service = service

    if STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/")
    async def index():
        return FileResponse(str(STATIC_DIR / "index.html"))

    @app.get("/api/health")
    async def health():
        snap = service.get_snapshot_state()
        return {
            "status": "ok",
            "telemetry": snap["telemetry"],
            "enrolled_persons": len(service.pipeline.registry.list_persons()),
        }

    @app.get("/api/config")
    async def get_config():
        return service.get_runtime_config()

    @app.patch("/api/config")
    async def patch_config(payload: ConfigPatchRequest):
        return service.update_runtime_config(payload)

    @app.post("/api/source")
    async def switch_source(payload: SourceSwitchRequest):
        active = service.switch_source(payload.source)
        return {"status": "switched", "source": active}

    @app.get("/api/events")
    async def list_events():
        with service._state_lock:
            return {"events": list(service._events)}

    @app.get("/api/registry")
    async def list_registry():
        persons = service.pipeline.registry.list_persons()
        return {
            "backend": service.pipeline.registry.backend_name,
            "persons": [
                {
                    "person_id": p.person_id,
                    "name": p.name,
                    "sample_count": p.sample_count,
                    "created_at": p.created_at,
                    "updated_at": p.updated_at,
                }
                for p in persons
            ],
        }

    @app.post("/api/registry/enroll")
    async def enroll_upload(
        name: str = Form(...),
        force: bool = Form(False),
        files: List[UploadFile] = File(...),
    ):
        decoded: List[np.ndarray] = []
        failed_files: List[str] = []
        for f in files:
            raw = await f.read()
            if not raw:
                continue
            arr = np.frombuffer(raw, dtype=np.uint8)
            img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if img is not None:
                decoded.append(img)
            else:
                failed_files.append(f.filename or "unknown")

        if not decoded:
            extra = f" (unreadable: {', '.join(failed_files[:3])})" if failed_files else ""
            raise HTTPException(status_code=400, detail=f"No valid image files provided{extra}.")

        status_code, body = await asyncio.to_thread(
            service.enroll_images,
            name=name,
            images=decoded,
            force=force,
            tag="web_upload",
        )
        return JSONResponse(status_code=status_code, content=body)

    @app.post("/api/registry/enroll-snapshot")
    async def enroll_snapshot(payload: SnapshotEnrollRequest):
        with service._state_lock:
            raw_frame = None if service._latest_raw_frame is None else service._latest_raw_frame.copy()
        if raw_frame is None:
            raise HTTPException(status_code=503, detail="No live video frame available yet.")
        clean_face_count = await asyncio.to_thread(service.count_clean_faces_in_frame, raw_frame)
        if clean_face_count > 1:
            raise HTTPException(
                status_code=400,
                detail=(
                    f"{clean_face_count} people visible in Capture Live frame. "
                    "Keep only the person being enrolled in frame, or use Upload & Enroll with solo photos."
                ),
            )
        status_code, body = await asyncio.to_thread(
            service.enroll_images,
            name=payload.name,
            images=[raw_frame],
            force=payload.force,
            tag="web_snapshot",
        )
        return JSONResponse(status_code=status_code, content=body)

    @app.delete("/api/registry/{person_id}")
    async def delete_person(person_id: str):
        existing = service.pipeline.registry.get_person(person_id)
        if existing is None:
            raise HTTPException(status_code=404, detail="Person not found in registry.")
        deleted = service.pipeline.registry.delete_person(existing.person_id)
        if not deleted:
            raise HTTPException(status_code=404, detail="Person not found in registry.")
        service.pipeline.matcher.invalidate_person(existing.person_id)
        if service.on_registry_mutation is not None:
            try:
                service.on_registry_mutation()
            except Exception as exc:
                logger.warning("Registry persistence hook warning: %s", exc)
        service._emit_event(
            kind="REGISTRY",
            message=f"Deleted '{existing.name}' from registry",
            person=existing.name,
            modality="[REG]",
        )
        return {"deleted": True, "person_id": existing.person_id, "name": existing.name}

    @app.get("/api/stream")
    async def video_stream():
        async def _mjpeg_generator():
            last_seq = -1
            while not service._stop_event.is_set():
                def _wait_next() -> Tuple[int, bytes]:
                    with service._frame_cond:
                        if service._frame_seq == last_seq:
                            service._frame_cond.wait(timeout=0.5)
                        return service._frame_seq, service._latest_jpeg

                seq, jpeg = await asyncio.to_thread(_wait_next)
                if not jpeg:
                    await asyncio.sleep(0.02)
                    continue
                last_seq = seq
                yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpeg + b"\r\n"

        return StreamingResponse(_mjpeg_generator(), media_type="multipart/x-mixed-replace; boundary=frame")

    @app.websocket("/ws/events")
    async def ws_events(websocket: WebSocket):
        await websocket.accept()
        last_seq = 0
        try:
            # Send initial snapshot including recent history
            init_snap = service.get_snapshot_state(since_event_seq=0)
            last_seq = init_snap["latest_event_seq"]
            await websocket.send_json(init_snap)

            while True:
                await asyncio.sleep(0.12)
                snap = service.get_snapshot_state(since_event_seq=last_seq)
                last_seq = snap["latest_event_seq"]
                await websocket.send_json(snap)
        except WebSocketDisconnect:
            pass
        except Exception as exc:
            logger.debug("WebSocket session ended: %s", exc)

    @app.post("/api/infer-frame")
    async def infer_frame_http(file: UploadFile = File(...)):
        raw = await file.read()
        if not raw:
            raise HTTPException(status_code=400, detail="Empty frame payload.")
        res = await asyncio.to_thread(service.process_external_jpeg, raw)
        if res is None:
            raise HTTPException(status_code=400, detail="Invalid image frame.")
        return res

    @app.websocket("/ws/infer")
    async def ws_infer(websocket: WebSocket):
        await websocket.accept()
        include_image = websocket.query_params.get("format", "jpeg").lower() != "json"
        try:
            while True:
                raw_bytes = await websocket.receive_bytes()
                res = await asyncio.to_thread(service.process_external_jpeg, raw_bytes, include_image)
                if res is not None:
                    await websocket.send_json(res)
        except WebSocketDisconnect:
            pass
        except Exception as exc:
            logger.debug("Browser-cam infer WebSocket ended: %s", exc)

    return app


def main() -> None:
    parser = argparse.ArgumentParser(description="PoseID Dark-Mode Web Dashboard Server")
    parser.add_argument("--config", type=str, default=None, help="Path to config.yaml")
    parser.add_argument("--source", type=str, default=None, help="Override video source (0, RTSP, or MP4)")
    parser.add_argument("--host", type=str, default=None, help="Bind host")
    parser.add_argument("--port", type=int, default=None, help="Bind port")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    cfg = load_config(args.config)
    app = create_app(cfg=cfg, source_override=args.source)
    uvicorn.run(
        app,
        host=args.host or cfg.web.host,
        port=args.port or cfg.web.port,
        log_level="info",
    )


if __name__ == "__main__":
    main()
