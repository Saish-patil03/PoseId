"""Stage 1 — Threaded Video Capture, YOLO-Pose Estimation & BoT-SORT Tracking."""

from __future__ import annotations

import logging
import os
import queue
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple, Union

import cv2
import numpy as np

from src.config import PoseIDConfig, SourceConfig, detect_torch_device

logger = logging.getLogger(__name__)


@dataclass
class CapturedFrame:
    """Frame packet emitted by ThreadedVideoCapture."""

    frame: np.ndarray
    frame_idx: int
    timestamp: float
    capture_ms: float


@dataclass
class TrackedPerson:
    """Single tracked person detection with 17 COCO skeletal keypoints."""

    track_id: int
    bbox: np.ndarray          # float32 [x1, y1, x2, y2] in pixel coordinates
    confidence: float
    keypoints: np.ndarray     # float32 shape (17, 3) -> [x, y, visibility_conf]


@dataclass
class PerceptionResult:
    """Output of Stage 1 for a single frame."""

    frame: np.ndarray
    frame_idx: int
    timestamp: float
    tracks: List[TrackedPerson] = field(default_factory=list)
    capture_ms: float = 0.0
    pose_ms: float = 0.0


def parse_video_source(raw_source: Union[int, str]) -> Tuple[Union[int, str], bool]:
    """Normalize source value and determine whether it is a live stream."""
    if isinstance(raw_source, int):
        return raw_source, True

    text = str(raw_source).strip()
    if text.isdigit():
        return int(text), True

    lower = text.lower()
    is_live = lower.startswith(("rtsp://", "rtsps://", "http://", "https://", "v4l2://"))
    return text, is_live


class ThreadedVideoCapture:
    """Background capture thread with latest-frame queue to eliminate buffer lag."""

    def __init__(self, source_cfg: SourceConfig, source_override: Optional[Union[int, str]] = None) -> None:
        raw_src = source_cfg.input if source_override is None else source_override
        self.source, self.is_live = parse_video_source(raw_src)
        self.width = source_cfg.width
        self.height = source_cfg.height
        self.fps = source_cfg.fps
        self.reconnect_delay_sec = source_cfg.reconnect_delay_sec
        self.drop_stale = self.is_live if source_cfg.drop_stale is None else bool(source_cfg.drop_stale)

        max_q = max(1, source_cfg.max_queue_size) if self.drop_stale else max(4, source_cfg.max_queue_size)
        self._queue: queue.Queue[Optional[CapturedFrame]] = queue.Queue(maxsize=max_q)
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._cap: Optional[cv2.VideoCapture] = None
        self._lock = threading.Lock()

        self.frame_idx = 0
        self.dropped_frames = 0
        self.eof = False
        self.opened = False
        self.last_error: Optional[str] = None

    def _open_capture(self) -> Optional[cv2.VideoCapture]:
        if not self.is_live and isinstance(self.source, str) and not Path(self.source).exists():
            self.last_error = f"Video file not found: {self.source}"
            logger.error(self.last_error)
            return None

        cap = cv2.VideoCapture(self.source)
        if not cap.isOpened():
            self.last_error = f"Failed to open video source: {self.source!r}"
            logger.warning(self.last_error)
            cap.release()
            return None

        if self.is_live:
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            if isinstance(self.source, int):
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
                cap.set(cv2.CAP_PROP_FPS, self.fps)

        self.opened = True
        self.last_error = None
        return cap

    def start(self) -> "ThreadedVideoCapture":
        if self._thread is not None and self._thread.is_alive():
            return self
        self._stop_event.clear()
        self.eof = False
        if sys.platform == "darwin" and isinstance(self.source, int):
            # Open integer webcam on caller/main thread so AVFoundation can complete camera auth cleanly
            with self._lock:
                if self._cap is None or not self._cap.isOpened():
                    self._cap = self._open_capture()
            os.environ.setdefault("OPENCV_AVFOUNDATION_SKIP_AUTH", "1")
        self._thread = threading.Thread(target=self._reader_loop, name="PoseID-Capture", daemon=True)
        self._thread.start()
        return self

    def _push_frame(self, pkt: CapturedFrame) -> None:
        if self.drop_stale:
            while self._queue.full():
                try:
                    self._queue.get_nowait()
                    self.dropped_frames += 1
                except queue.Empty:
                    break
            try:
                self._queue.put_nowait(pkt)
            except queue.Full:
                self.dropped_frames += 1
        else:
            while not self._stop_event.is_set():
                try:
                    self._queue.put(pkt, timeout=0.1)
                    return
                except queue.Full:
                    continue

    def _reader_loop(self) -> None:
        consecutive_failures = 0
        while not self._stop_event.is_set():
            with self._lock:
                if self._cap is None or not self._cap.isOpened():
                    self._cap = self._open_capture()
                    cap = self._cap
                    consecutive_failures = 0
                else:
                    cap = self._cap

            if cap is None:
                if not self.is_live:
                    self.eof = True
                    self._push_sentinel()
                    break
                time.sleep(self.reconnect_delay_sec)
                continue

            t0 = time.perf_counter()
            ok, frame = cap.read()
            read_ms = (time.perf_counter() - t0) * 1000.0

            if not ok or frame is None:
                if not self.is_live:
                    self.eof = True
                    self._push_sentinel()
                    break
                consecutive_failures += 1
                if consecutive_failures < 5:
                    time.sleep(0.03)
                    continue
                logger.warning("Capture read failed on %r; reconnecting in %.1fs", self.source, self.reconnect_delay_sec)
                with self._lock:
                    if self._cap is not None:
                        self._cap.release()
                        self._cap = None
                consecutive_failures = 0
                time.sleep(self.reconnect_delay_sec)
                continue

            consecutive_failures = 0
            self.frame_idx += 1
            pkt = CapturedFrame(
                frame=frame,
                frame_idx=self.frame_idx,
                timestamp=time.time(),
                capture_ms=read_ms,
            )
            self._push_frame(pkt)

        with self._lock:
            if self._cap is not None:
                self._cap.release()
                self._cap = None

    def _push_sentinel(self) -> None:
        while not self._stop_event.is_set():
            try:
                self._queue.put(None, timeout=0.1)
                return
            except queue.Full:
                if self.drop_stale:
                    try:
                        self._queue.get_nowait()
                    except queue.Empty:
                        pass

    def read(self, timeout_sec: float = 1.0) -> Optional[CapturedFrame]:
        """Retrieve next frame (returns None on timeout or stream EOF)."""
        try:
            pkt = self._queue.get(timeout=timeout_sec)
        except queue.Empty:
            return None
        if pkt is None:
            self.eof = True
            return None
        return pkt

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        with self._lock:
            if self._cap is not None:
                self._cap.release()
                self._cap = None

    def __enter__(self) -> "ThreadedVideoCapture":
        return self.start()

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.stop()


class PosePerception:
    """YOLO-Pose + BoT-SORT tracking perception stage."""

    def __init__(self, cfg: PoseIDConfig) -> None:
        self.cfg = cfg
        self.device = detect_torch_device(cfg.device.preferred)
        self.model_name = cfg.perception.pose_model
        self.tracker_config = cfg.perception.tracker_config
        self.conf_threshold = cfg.perception.conf_threshold
        self.iou_threshold = cfg.perception.iou_threshold
        self.imgsz = cfg.perception.imgsz
        self.classes = cfg.perception.classes

        from ultralytics import YOLO

        model_path = self._resolve_model_path(self.model_name)
        logger.info("Loading YOLO-Pose model %s on device=%s (tracker=%s)", model_path, self.device, self.tracker_config)
        self.model = YOLO(model_path)
        self._track_lock = threading.Lock()

    def _resolve_model_path(self, model_name: str) -> str:
        candidate = self.cfg.resolve_path(model_name)
        if candidate.exists():
            return str(candidate)
        models_dir_candidate = self.cfg.resolve_path(Path("models") / model_name)
        if models_dir_candidate.exists():
            return str(models_dir_candidate)
        return model_name

    def reset_tracker(self) -> None:
        """Reset BoT-SORT internal tracker state when switching video sources."""
        with self._track_lock:
            predictor = getattr(self.model, "predictor", None)
            if predictor is not None:
                trackers = getattr(predictor, "trackers", None)
                if trackers:
                    for tracker in trackers:
                        if hasattr(tracker, "reset"):
                            tracker.reset()
                else:
                    self.model.predictor = None

    def _run_yolo(self, frame: np.ndarray, track: bool) -> list:
        kwargs = {
            "conf": self.conf_threshold,
            "iou": self.iou_threshold,
            "imgsz": self.imgsz,
            "classes": self.classes,
            "device": self.device,
            "verbose": False,
        }
        try:
            if track:
                return self.model.track(
                    frame,
                    persist=True,
                    tracker=self.tracker_config,
                    **kwargs,
                )
            return self.model.predict(frame, **kwargs)
        except RuntimeError as exc:
            if self.device == "mps":
                logger.warning("MPS runtime error in YOLO-Pose (%s); falling back to CPU.", exc)
                self.device = "cpu"
                kwargs["device"] = "cpu"
                if track:
                    return self.model.track(
                        frame,
                        persist=True,
                        tracker=self.tracker_config,
                        **kwargs,
                    )
                return self.model.predict(frame, **kwargs)
            raise

    @staticmethod
    def _extract_tracks(results: list, frame_shape: Tuple[int, int, int], assign_dummy_ids: bool = False) -> List[TrackedPerson]:
        if not results:
            return []

        res = results[0]
        boxes = getattr(res, "boxes", None)
        if boxes is None or len(boxes) == 0:
            return []

        h, w = frame_shape[:2]
        xyxy = boxes.xyxy.detach().cpu().numpy().astype(np.float32)
        confs = boxes.conf.detach().cpu().numpy().astype(np.float32)

        raw_ids = getattr(boxes, "id", None)
        if raw_ids is not None:
            track_ids = raw_ids.int().detach().cpu().numpy().tolist()
        elif assign_dummy_ids:
            track_ids = [-(idx + 1) for idx in range(len(xyxy))]
        else:
            # Tracker has not confirmed track IDs yet on this detection
            return []

        kpts_obj = getattr(res, "keypoints", None)
        if kpts_obj is not None and getattr(kpts_obj, "data", None) is not None:
            kpts_arr = kpts_obj.data.detach().cpu().numpy().astype(np.float32)
        else:
            kpts_arr = np.zeros((len(xyxy), 17, 3), dtype=np.float32)

        tracks: List[TrackedPerson] = []
        for idx, (box, conf, tid) in enumerate(zip(xyxy, confs, track_ids)):
            clipped = np.array(
                [
                    float(np.clip(box[0], 0.0, w - 1.0)),
                    float(np.clip(box[1], 0.0, h - 1.0)),
                    float(np.clip(box[2], 0.0, float(w))),
                    float(np.clip(box[3], 0.0, float(h))),
                ],
                dtype=np.float32,
            )
            if clipped[2] - clipped[0] < 2.0 or clipped[3] - clipped[1] < 2.0:
                continue

            kpt = kpts_arr[idx] if idx < len(kpts_arr) else np.zeros((17, 3), dtype=np.float32)
            tracks.append(
                TrackedPerson(
                    track_id=int(tid),
                    bbox=clipped,
                    confidence=float(conf),
                    keypoints=kpt,
                )
            )
        return tracks

    def process_frame(
        self,
        frame: np.ndarray,
        frame_idx: int = 0,
        timestamp: Optional[float] = None,
        capture_ms: float = 0.0,
    ) -> PerceptionResult:
        """Run YOLO-Pose + BoT-SORT on a single BGR frame."""
        t0 = time.perf_counter()
        with self._track_lock:
            results = self._run_yolo(frame, track=True)
        pose_ms = (time.perf_counter() - t0) * 1000.0

        tracks = self._extract_tracks(results, frame.shape, assign_dummy_ids=False)
        return PerceptionResult(
            frame=frame,
            frame_idx=frame_idx,
            timestamp=time.time() if timestamp is None else timestamp,
            tracks=tracks,
            capture_ms=capture_ms,
            pose_ms=pose_ms,
        )

    def detect_single(self, frame: np.ndarray) -> List[TrackedPerson]:
        """Run stateless YOLO-Pose without mutating BoT-SORT tracker state."""
        with self._track_lock:
            results = self._run_yolo(frame, track=False)
        return self._extract_tracks(results, frame.shape, assign_dummy_ids=True)
