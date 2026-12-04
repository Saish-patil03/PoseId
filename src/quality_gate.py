"""Stage 2 — Pose-Guided Quality Gate (Head Yaw, Laplacian Sharpness, Resolution)."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import numpy as np

from src.config import QualityGateConfig

# COCO 17-keypoint indices
KP_NOSE = 0
KP_LEFT_EYE = 1
KP_RIGHT_EYE = 2
KP_LEFT_EAR = 3
KP_RIGHT_EAR = 4
KP_LEFT_SHOULDER = 5
KP_RIGHT_SHOULDER = 6


@dataclass
class QualityResult:
    """Decision and diagnostic metrics produced by Stage 2 Quality Gate."""

    passed: bool
    rejection_reason: Optional[str]
    frontality_score: float         # [0.0, 1.0], higher = more frontal
    estimated_yaw_deg: float        # [0.0, 90.0], lower = more frontal
    sharpness: float                # Variance of Laplacian on face ROI
    face_width: int
    face_height: int
    face_roi: Optional[Tuple[int, int, int, int]]        # [x1, y1, x2, y2]
    head_crop_roi: Optional[Tuple[int, int, int, int]]   # Expanded ROI for SCRFD
    gate_ms: float = 0.0
    face_anchors: Tuple[Tuple[float, float], ...] = ()   # Visible facial keypoints (nose, eyes)

    @property
    def quality_score(self) -> float:
        """Composite [0, 1] quality indicator useful for template ranking."""
        sharp_norm = min(1.0, self.sharpness / 300.0)
        res_norm = min(1.0, min(self.face_width, self.face_height) / 160.0)
        return float(0.45 * self.frontality_score + 0.35 * sharp_norm + 0.20 * res_norm)


def compute_laplacian_variance(bgr_crop: np.ndarray, canonical_max_side: int = 112) -> float:
    """Compute scale-normalized Variance of Laplacian on a BGR face crop.

    Crops larger than ``canonical_max_side`` (112 px, matching ArcFace input) are
    downscaled with INTER_AREA so close-up smooth portraits are judged consistently
    with mid-range detections, while smaller crops are never upscaled.
    """
    if bgr_crop is None or bgr_crop.size == 0 or bgr_crop.shape[0] < 4 or bgr_crop.shape[1] < 4:
        return 0.0
    h, w = bgr_crop.shape[:2]
    max_dim = max(h, w)
    if max_dim > canonical_max_side:
        scale = canonical_max_side / float(max_dim)
        new_w = max(4, int(round(w * scale)))
        new_h = max(4, int(round(h * scale)))
        bgr_crop = cv2.resize(bgr_crop, (new_w, new_h), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(bgr_crop, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def _clip_box(x1: float, y1: float, x2: float, y2: float, img_w: int, img_h: int) -> Optional[Tuple[int, int, int, int]]:
    ix1 = max(0, int(math.floor(x1)))
    iy1 = max(0, int(math.floor(y1)))
    ix2 = min(img_w, int(math.ceil(x2)))
    iy2 = min(img_h, int(math.ceil(y2)))
    if ix2 <= ix1 + 1 or iy2 <= iy1 + 1:
        return None
    return (ix1, iy1, ix2, iy2)


def estimate_yaw_and_frontality(
    nose: Optional[np.ndarray],
    left_eye: Optional[np.ndarray],
    right_eye: Optional[np.ndarray],
    left_ear: Optional[np.ndarray] = None,
    right_ear: Optional[np.ndarray] = None,
) -> Tuple[float, float, Optional[str]]:
    """Estimate head yaw angle (degrees) and frontality score [0, 1] from facial landmarks.

    All passed keypoints are 2D (x, y) arrays or None if occluded/low-confidence.
    The projection along the eye baseline makes yaw estimation roll-invariant.
    """
    if nose is None and (left_eye is None or right_eye is None):
        return 90.0, 0.0, "back_or_occluded"

    if left_eye is not None and right_eye is not None and nose is not None:
        eye_vec = right_eye - left_eye
        eye_dist = float(np.linalg.norm(eye_vec))
        if eye_dist < 4.0:
            return 85.0, 0.05, "low_resolution"

        u = eye_vec / eye_dist
        eye_mid = 0.5 * (left_eye + right_eye)
        # Normalized lateral displacement of nose along the eye baseline
        r_eyes = abs(float(np.dot(nose - eye_mid, u))) / (0.5 * eye_dist)

        ratio = r_eyes
        if left_ear is not None and right_ear is not None:
            d_l = abs(float(np.dot(left_ear - nose, u)))
            d_r = abs(float(np.dot(right_ear - nose, u)))
            ear_asym = abs(d_l - d_r) / max(d_l + d_r, 1e-6)
            ratio = 0.65 * r_eyes + 0.35 * ear_asym
        elif (left_ear is not None) ^ (right_ear is not None):
            # One ear occluded: moderate yaw penalty if nose is already shifted
            if r_eyes > 0.30:
                ratio = r_eyes + 0.12

        # Physical 3D perspective approximation: r_eyes ~= 0.71 * tan(yaw)
        yaw_deg = float(np.clip(math.degrees(math.atan(ratio / 0.71)), 0.0, 90.0))
        frontality = float(np.clip(1.0 - (yaw_deg / 65.0), 0.0, 1.0))
        return yaw_deg, frontality, None

    if nose is not None and (left_eye is not None or right_eye is not None):
        # Only one eye visible alongside nose -> strong side profile
        return 60.0, 0.20, "extreme_yaw"

    # Eyes visible without nose or nose without eyes
    return 70.0, 0.15, "partial_face_keypoints"


class QualityGate:
    """Pose-guided face quality gate protecting Stage 3 & 4 from bad crops."""

    def __init__(self, cfg: QualityGateConfig) -> None:
        self.cfg = cfg

    def _visible_kp(self, keypoints: np.ndarray, idx: int) -> Optional[np.ndarray]:
        if keypoints is None or idx >= len(keypoints):
            return None
        x, y, conf = float(keypoints[idx, 0]), float(keypoints[idx, 1]), float(keypoints[idx, 2])
        if conf < self.cfg.min_keypoint_conf or (x <= 0.0 and y <= 0.0):
            return None
        return np.array([x, y], dtype=np.float32)

    def _derive_face_rois(
        self,
        frame_shape: Tuple[int, int, int],
        person_bbox: np.ndarray,
        keypoints: np.ndarray,
    ) -> Tuple[Optional[Tuple[int, int, int, int]], Optional[Tuple[int, int, int, int]]]:
        img_h, img_w = frame_shape[:2]
        nose = self._visible_kp(keypoints, KP_NOSE)
        l_eye = self._visible_kp(keypoints, KP_LEFT_EYE)
        r_eye = self._visible_kp(keypoints, KP_RIGHT_EYE)
        l_ear = self._visible_kp(keypoints, KP_LEFT_EAR)
        r_ear = self._visible_kp(keypoints, KP_RIGHT_EAR)

        pts = [p for p in (nose, l_eye, r_eye, l_ear, r_ear) if p is not None]
        if not pts:
            return None, None

        if l_eye is not None and r_eye is not None:
            eye_dist = float(np.linalg.norm(r_eye - l_eye))
            ear_dist = float(np.linalg.norm(r_ear - l_ear)) if (l_ear is not None and r_ear is not None) else 0.0
            base_w = max(2.25 * eye_dist, 1.05 * ear_dist, 16.0)
            base_h = base_w * 1.15
            eye_mid = 0.5 * (l_eye + r_eye)
            if nose is not None:
                cx = float(0.5 * eye_mid[0] + 0.5 * nose[0])
                cy = float(0.45 * eye_mid[1] + 0.55 * nose[1] + 0.12 * eye_dist)
            else:
                cx = float(eye_mid[0])
                cy = float(eye_mid[1] + 0.25 * eye_dist)
        else:
            stacked = np.stack(pts, axis=0)
            min_xy = stacked.min(axis=0)
            max_xy = stacked.max(axis=0)
            span_w = max(float(max_xy[0] - min_xy[0]), 0.18 * float(person_bbox[2] - person_bbox[0]), 24.0)
            base_w = span_w * 1.35
            base_h = base_w * 1.15
            cx = float(0.5 * (min_xy[0] + max_xy[0]))
            cy = float(0.5 * (min_xy[1] + max_xy[1]) + 0.1 * base_h)

        tight_w = base_w * (1.0 + self.cfg.face_crop_expand)
        tight_h = base_h * (1.0 + self.cfg.face_crop_expand)
        face_roi = _clip_box(cx - 0.5 * tight_w, cy - 0.5 * tight_h, cx + 0.5 * tight_w, cy + 0.5 * tight_h, img_w, img_h)

        search_w = base_w * self.cfg.head_search_expand
        search_h = base_h * self.cfg.head_search_expand
        head_roi = _clip_box(cx - 0.5 * search_w, cy - 0.5 * search_h, cx + 0.5 * search_w, cy + 0.5 * search_h, img_w, img_h)
        return face_roi, head_roi

    def evaluate(
        self,
        frame: np.ndarray,
        person_bbox: np.ndarray,
        keypoints: np.ndarray,
    ) -> QualityResult:
        """Evaluate pose frontality, face ROI resolution, and Laplacian sharpness."""
        t0 = time.perf_counter()

        nose = self._visible_kp(keypoints, KP_NOSE)
        l_eye = self._visible_kp(keypoints, KP_LEFT_EYE)
        r_eye = self._visible_kp(keypoints, KP_RIGHT_EYE)
        l_ear = self._visible_kp(keypoints, KP_LEFT_EAR)
        r_ear = self._visible_kp(keypoints, KP_RIGHT_EAR)

        yaw_deg, frontality, pose_issue = estimate_yaw_and_frontality(nose, l_eye, r_eye, l_ear, r_ear)
        face_roi, head_roi = self._derive_face_rois(frame.shape, person_bbox, keypoints)
        face_anchors = tuple((float(p[0]), float(p[1])) for p in (nose, l_eye, r_eye) if p is not None)

        if face_roi is None:
            return QualityResult(
                passed=False,
                rejection_reason=pose_issue or "no_face_keypoints",
                frontality_score=frontality,
                estimated_yaw_deg=yaw_deg,
                sharpness=0.0,
                face_width=0,
                face_height=0,
                face_roi=None,
                head_crop_roi=None,
                gate_ms=(time.perf_counter() - t0) * 1000.0,
                face_anchors=face_anchors,
            )

        x1, y1, x2, y2 = face_roi
        face_w = x2 - x1
        face_h = y2 - y1
        face_crop = frame[y1:y2, x1:x2]
        sharpness = compute_laplacian_variance(face_crop)

        reason: Optional[str] = None
        if pose_issue is not None:
            reason = pose_issue
        elif yaw_deg > self.cfg.max_yaw_degrees or frontality < self.cfg.min_frontality_score:
            reason = "extreme_yaw"
        elif face_w < self.cfg.min_face_width or face_h < self.cfg.min_face_height:
            reason = "low_resolution"
        elif sharpness < self.cfg.min_laplacian_var:
            reason = "blurry"

        return QualityResult(
            passed=(reason is None),
            rejection_reason=reason,
            frontality_score=frontality,
            estimated_yaw_deg=yaw_deg,
            sharpness=sharpness,
            face_width=face_w,
            face_height=face_h,
            face_roi=face_roi,
            head_crop_roi=head_roi,
            gate_ms=(time.perf_counter() - t0) * 1000.0,
            face_anchors=face_anchors,
        )

    def evaluate_detected_face(
        self,
        frame: np.ndarray,
        face_bbox: Tuple[int, int, int, int],
        kps5: Optional[np.ndarray] = None,
    ) -> QualityResult:
        """Evaluate an already-detected face bounding box (e.g. for portrait enrollment)."""
        t0 = time.perf_counter()
        img_h, img_w = frame.shape[:2]
        clipped = _clip_box(face_bbox[0], face_bbox[1], face_bbox[2], face_bbox[3], img_w, img_h)
        if clipped is None:
            return QualityResult(
                passed=False,
                rejection_reason="invalid_face_box",
                frontality_score=0.0,
                estimated_yaw_deg=90.0,
                sharpness=0.0,
                face_width=0,
                face_height=0,
                face_roi=None,
                head_crop_roi=None,
                gate_ms=(time.perf_counter() - t0) * 1000.0,
            )

        x1, y1, x2, y2 = clipped
        face_w = x2 - x1
        face_h = y2 - y1
        sharpness = compute_laplacian_variance(frame[y1:y2, x1:x2])

        if kps5 is not None and len(kps5) >= 3:
            # InsightFace kps5: [0]=left_eye (viewer left), [1]=right_eye, [2]=nose
            yaw_deg, frontality, pose_issue = estimate_yaw_and_frontality(
                nose=np.asarray(kps5[2], dtype=np.float32),
                left_eye=np.asarray(kps5[0], dtype=np.float32),
                right_eye=np.asarray(kps5[1], dtype=np.float32),
            )
        else:
            yaw_deg, frontality, pose_issue = 0.0, 1.0, None

        reason: Optional[str] = None
        if pose_issue is not None:
            reason = pose_issue
        elif yaw_deg > self.cfg.max_yaw_degrees or frontality < self.cfg.min_frontality_score:
            reason = "extreme_yaw"
        elif face_w < self.cfg.min_face_width or face_h < self.cfg.min_face_height:
            reason = "low_resolution"
        elif sharpness < self.cfg.min_laplacian_var:
            reason = "blurry"

        return QualityResult(
            passed=(reason is None),
            rejection_reason=reason,
            frontality_score=frontality,
            estimated_yaw_deg=yaw_deg,
            sharpness=sharpness,
            face_width=face_w,
            face_height=face_h,
            face_roi=clipped,
            head_crop_roi=clipped,
            gate_ms=(time.perf_counter() - t0) * 1000.0,
        )
