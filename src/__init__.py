"""PoseID — Real-Time Multi-Modal Person Identity Detection System."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


def bbox_iou(box_a: Sequence[float] | np.ndarray, box_b: Sequence[float] | np.ndarray) -> float:
    ax1, ay1, ax2, ay2 = float(box_a[0]), float(box_a[1]), float(box_a[2]), float(box_a[3])
    bx1, by1, bx2, by2 = float(box_b[0]), float(box_b[1]), float(box_b[2]), float(box_b[3])
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter = (ix2 - ix1) * (iy2 - iy1)
    area_a = max(ax2 - ax1, 0.0) * max(ay2 - ay1, 0.0)
    area_b = max(bx2 - bx1, 0.0) * max(by2 - by1, 0.0)
    union = area_a + area_b - inter
    return (inter / union) if union > 1e-6 else 0.0

from src.config import PoseIDConfig, load_config
from src.identity_engine import BodyReIDResult, FaceExtractionResult, IdentityEngine
from src.matcher import (
    STATE_LOCKED,
    STATE_UNKNOWN,
    STATE_VERIFYING,
    IdentityMatcher,
    TrackDecision,
)
from src.perception import PerceptionResult, PosePerception, ThreadedVideoCapture, TrackedPerson
from src.quality_gate import QualityGate, QualityResult
from src.registry import ConflictInfo, EmbeddingRegistry, PersonSummary
from src.visualizer import FrameTelemetry, PoseIDVisualizer

__all__ = [
    "BodyReIDResult",
    "ConflictInfo",
    "EmbeddingRegistry",
    "FaceExtractionResult",
    "FrameTelemetry",
    "IdentityEngine",
    "IdentityMatcher",
    "PerceptionResult",
    "PersonSummary",
    "PipelineStepResult",
    "PoseIDConfig",
    "PoseIDPipeline",
    "PoseIDVisualizer",
    "PosePerception",
    "QualityGate",
    "QualityResult",
    "STATE_LOCKED",
    "STATE_UNKNOWN",
    "STATE_VERIFYING",
    "ThreadedVideoCapture",
    "TrackDecision",
    "TrackedPerson",
    "bbox_iou",
    "load_config",
]


@dataclass
class PipelineStepResult:
    """Complete per-frame output across all 4 PoseID pipeline stages."""

    frame: np.ndarray
    frame_idx: int
    timestamp: float
    tracks: List[TrackedPerson] = field(default_factory=list)
    decisions: Dict[int, TrackDecision] = field(default_factory=dict)
    telemetry: FrameTelemetry = field(default_factory=FrameTelemetry)


class PoseIDPipeline:
    """Cohesive 4-stage inference pipeline shared by CLI, Web Dashboard, and Benchmark."""

    def __init__(
        self,
        cfg: PoseIDConfig,
        perception: Optional[PosePerception] = None,
        quality_gate: Optional[QualityGate] = None,
        identity_engine: Optional[IdentityEngine] = None,
        registry: Optional[EmbeddingRegistry] = None,
        matcher: Optional[IdentityMatcher] = None,
    ) -> None:
        self.cfg = cfg
        self.perception = perception or PosePerception(cfg)
        self.quality_gate = quality_gate or QualityGate(cfg.quality_gate)
        self.identity_engine = identity_engine or IdentityEngine(cfg, load_reid=True)
        self.registry = registry or EmbeddingRegistry(cfg.registry, base_dir=cfg.base_dir)
        self.matcher = matcher or IdentityMatcher(self.registry, cfg.matcher, cfg.identity)

        self._ema_fps: float = 0.0
        self._last_step_wall: Optional[float] = None

    def reset(self) -> None:
        """Reset tracking and temporal identity states (e.g. when changing video source)."""
        self.perception.reset_tracker()
        self.matcher.reset_tracks()
        self._last_step_wall = None

    def process_frame(
        self,
        frame: np.ndarray,
        frame_idx: int,
        timestamp: Optional[float] = None,
        capture_ms: float = 0.0,
    ) -> PipelineStepResult:
        """Execute Stage 1 -> Stage 2 -> Stage 3 -> Stage 4 on one BGR frame."""
        step_t0 = time.perf_counter()
        ts = time.time() if timestamp is None else timestamp

        perc = self.perception.process_frame(
            frame=frame,
            frame_idx=frame_idx,
            timestamp=ts,
            capture_ms=capture_ms,
        )
        active_track_ids = [trk.track_id for trk in perc.tracks]
        self.matcher.begin_frame(active_track_ids, frame_idx, now_ts=ts)

        decisions: Dict[int, TrackDecision] = {}
        used_face_boxes: List[Tuple[int, int, int, int]] = []
        total_gate_ms = 0.0
        total_face_ms = 0.0
        total_reid_ms = 0.0

        for idx_trk, trk in enumerate(perc.tracks):
            q_res = self.quality_gate.evaluate(frame, trk.bbox, trk.keypoints)
            total_gate_ms += q_res.gate_ms

            need_face = self.matcher.should_run_face(trk.track_id, frame_idx)
            decision: Optional[TrackDecision] = None

            if need_face and q_res.passed:
                face_res = self.identity_engine.extract_face_embedding(
                    frame,
                    head_crop_roi=q_res.head_crop_roi,
                    quality_gate=self.quality_gate,
                    expected_anchors=q_res.face_anchors,
                )
                if face_res is not None and any(bbox_iou(face_res.face_bbox, used) >= 0.35 for used in used_face_boxes):
                    face_res = None
                if face_res is not None:
                    used_face_boxes.append(face_res.face_bbox)
                    total_face_ms += face_res.face_ms
                    decision = self.matcher.submit_face_observation(
                        track_id=trk.track_id,
                        frame_idx=frame_idx,
                        face_embedding=face_res.embedding,
                        quality=face_res.quality or q_res,
                        face_bbox=face_res.face_bbox,
                        kps5=face_res.kps5,
                        now_ts=ts,
                    )

            if decision is None:
                decision = self.matcher.get_track_decision(
                    track_id=trk.track_id,
                    frame_idx=frame_idx,
                    quality=q_res,
                )

            max_body_overlap = 0.0
            for j, other in enumerate(perc.tracks):
                if j != idx_trk:
                    max_body_overlap = max(max_body_overlap, bbox_iou(trk.bbox, other.bbox))

            if max_body_overlap <= 0.30 and self.matcher.should_run_reid(trk.track_id, frame_idx, q_res.passed):
                reid_res = self.identity_engine.extract_body_reid(frame, trk.bbox)
                if reid_res is not None:
                    total_reid_ms += reid_res.reid_ms
                    reid_decision = self.matcher.submit_body_reid(
                        track_id=trk.track_id,
                        frame_idx=frame_idx,
                        body_embedding=reid_res.embedding,
                        quality=q_res,
                        now_ts=ts,
                    )
                    if reid_decision is not None:
                        decision = reid_decision

            decisions[trk.track_id] = decision

        decisions = self.matcher.resolve_frame_conflicts(active_track_ids, frame_idx, decisions)

        proc_ms = (time.perf_counter() - step_t0) * 1000.0
        now_wall = time.perf_counter()
        if self._last_step_wall is not None:
            dt = max(now_wall - self._last_step_wall, 1e-4)
            inst_fps = 1.0 / dt
            self._ema_fps = inst_fps if self._ema_fps <= 0.0 else (0.85 * self._ema_fps + 0.15 * inst_fps)
        self._last_step_wall = now_wall

        locked_cnt = sum(1 for d in decisions.values() if d.state == STATE_LOCKED)
        verifying_cnt = sum(1 for d in decisions.values() if d.state == STATE_VERIFYING)
        unknown_cnt = sum(1 for d in decisions.values() if d.state == STATE_UNKNOWN)

        telemetry = FrameTelemetry(
            fps=self._ema_fps if self._ema_fps > 0.0 else (1000.0 / max(proc_ms, 1.0)),
            capture_ms=perc.capture_ms,
            pose_ms=perc.pose_ms,
            gate_ms=total_gate_ms,
            face_ms=total_face_ms,
            reid_ms=total_reid_ms,
            total_ms=proc_ms + perc.capture_ms,
            active_tracks=len(perc.tracks),
            locked_count=locked_cnt,
            verifying_count=verifying_cnt,
            unknown_count=unknown_cnt,
            device=self.perception.device,
            reid_backbone=self.identity_engine.reid_backbone_name,
        )

        return PipelineStepResult(
            frame=frame,
            frame_idx=frame_idx,
            timestamp=ts,
            tracks=perc.tracks,
            decisions=decisions,
            telemetry=telemetry,
        )
