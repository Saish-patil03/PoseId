"""OpenCV HUD, Skeletal Overlay & Identity State Visualizer for PoseID."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from src.matcher import STATE_LOCKED, STATE_UNKNOWN, STATE_VERIFYING, TrackDecision
from src.perception import TrackedPerson

# COCO 17-keypoint skeletal connectivity pairs
COCO_SKELETON: Tuple[Tuple[int, int], ...] = (
    (0, 1), (0, 2), (1, 3), (2, 4),          # Head
    (5, 6), (5, 7), (7, 9), (6, 8), (8, 10), # Arms
    (5, 11), (6, 12), (11, 12),              # Torso
    (11, 13), (13, 15), (12, 14), (14, 16),  # Legs
)

# BGR color palette aligned with dark-mode dashboard accents
COLOR_LOCKED = (129, 185, 16)    # #10B981 Emerald
COLOR_VERIFYING = (11, 158, 245) # #F59E0B Amber
COLOR_UNKNOWN = (77, 42, 255)    # #FF2A4D Crimson
COLOR_HUD_BG = (16, 12, 11)      # #0B0C10 Obsidian
COLOR_TEXT = (242, 244, 248)
COLOR_MUTED = (168, 174, 186)
COLOR_SKELETON_LINE = (230, 196, 86)
COLOR_KEYPOINT = (255, 255, 255)


@dataclass
class FrameTelemetry:
    """Per-frame latency and track statistics shown in the top-left HUD."""

    fps: float = 0.0
    capture_ms: float = 0.0
    pose_ms: float = 0.0
    gate_ms: float = 0.0
    face_ms: float = 0.0
    reid_ms: float = 0.0
    total_ms: float = 0.0
    active_tracks: int = 0
    locked_count: int = 0
    verifying_count: int = 0
    unknown_count: int = 0
    device: str = "cpu"
    reid_backbone: str = "osnet_x1_0"


def _state_color(state: str) -> Tuple[int, int, int]:
    if state == STATE_LOCKED:
        return COLOR_LOCKED
    if state == STATE_UNKNOWN:
        return COLOR_UNKNOWN
    return COLOR_VERIFYING


def _draw_corner_box(
    img: np.ndarray,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    color: Tuple[int, int, int],
    thickness: int = 2,
) -> None:
    cv2.rectangle(img, (x1, y1), (x2, y2), color, max(1, thickness - 1), cv2.LINE_AA)
    corner_len = max(12, min(26, (x2 - x1) // 5, (y2 - y1) // 5))
    c_thick = thickness + 1
    # Top-left
    cv2.line(img, (x1, y1), (x1 + corner_len, y1), color, c_thick, cv2.LINE_AA)
    cv2.line(img, (x1, y1), (x1, y1 + corner_len), color, c_thick, cv2.LINE_AA)
    # Top-right
    cv2.line(img, (x2, y1), (x2 - corner_len, y1), color, c_thick, cv2.LINE_AA)
    cv2.line(img, (x2, y1), (x2, y1 + corner_len), color, c_thick, cv2.LINE_AA)
    # Bottom-left
    cv2.line(img, (x1, y2), (x1 + corner_len, y2), color, c_thick, cv2.LINE_AA)
    cv2.line(img, (x1, y2), (x1, y2 - corner_len), color, c_thick, cv2.LINE_AA)
    # Bottom-right
    cv2.line(img, (x2, y2), (x2 - corner_len, y2), color, c_thick, cv2.LINE_AA)
    cv2.line(img, (x2, y2), (x2, y2 - corner_len), color, c_thick, cv2.LINE_AA)


class PoseIDVisualizer:
    """Clean OpenCV renderer for skeletal keypoints, identity boxes, and telemetry HUD."""

    def __init__(self, show_skeleton: bool = True, show_debug: bool = True, keypoint_conf: float = 0.35) -> None:
        self.show_skeleton = show_skeleton
        self.show_debug = show_debug
        self.keypoint_conf = keypoint_conf

    def draw_skeleton(self, canvas: np.ndarray, keypoints: np.ndarray, accent_color: Tuple[int, int, int]) -> None:
        if keypoints is None or len(keypoints) < 17:
            return
        for i, j in COCO_SKELETON:
            if keypoints[i, 2] >= self.keypoint_conf and keypoints[j, 2] >= self.keypoint_conf:
                p1 = (int(round(float(keypoints[i, 0]))), int(round(float(keypoints[i, 1]))))
                p2 = (int(round(float(keypoints[j, 0]))), int(round(float(keypoints[j, 1]))))
                cv2.line(canvas, p1, p2, COLOR_SKELETON_LINE, 2, cv2.LINE_AA)

        for idx in range(17):
            if keypoints[idx, 2] >= self.keypoint_conf:
                pt = (int(round(float(keypoints[idx, 0]))), int(round(float(keypoints[idx, 1]))))
                cv2.circle(canvas, pt, 3, accent_color, -1, cv2.LINE_AA)
                cv2.circle(canvas, pt, 3, COLOR_KEYPOINT, 1, cv2.LINE_AA)

    def draw_hud(
        self,
        canvas: np.ndarray,
        telemetry: FrameTelemetry,
        show_hotkeys: bool = True,
    ) -> None:
        h, w = canvas.shape[:2]
        panel_w = min(370, w - 24)
        panel_h = 136 if show_hotkeys else 112
        x0, y0 = 12, 12
        x1, y1 = x0 + panel_w, y0 + panel_h

        overlay = canvas.copy()
        cv2.rectangle(overlay, (x0, y0), (x1, y1), COLOR_HUD_BG, -1)
        cv2.addWeighted(overlay, 0.78, canvas, 0.22, 0.0, canvas)
        cv2.rectangle(canvas, (x0, y0), (x1, y1), (56, 62, 74), 1, cv2.LINE_AA)

        # Header line
        cv2.putText(
            canvas,
            f"PoseID  |  {telemetry.device.upper()}  |  {telemetry.fps:5.1f} FPS",
            (x0 + 12, y0 + 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            COLOR_TEXT,
            1,
            cv2.LINE_AA,
        )

        # Stage latencies line 1 & 2
        lat_1 = f"Cap {telemetry.capture_ms:4.1f}ms   Pose {telemetry.pose_ms:4.1f}ms   Gate {telemetry.gate_ms:4.1f}ms"
        lat_2 = f"Face {telemetry.face_ms:4.1f}ms  ReID {telemetry.reid_ms:4.1f}ms  Tot {telemetry.total_ms:4.1f}ms"
        cv2.putText(canvas, lat_1, (x0 + 12, y0 + 48), cv2.FONT_HERSHEY_SIMPLEX, 0.42, COLOR_MUTED, 1, cv2.LINE_AA)
        cv2.putText(canvas, lat_2, (x0 + 12, y0 + 68), cv2.FONT_HERSHEY_SIMPLEX, 0.42, COLOR_MUTED, 1, cv2.LINE_AA)

        # Track summary
        tracks_line = (
            f"Tracks: {telemetry.active_tracks}   "
            f"Lock: {telemetry.locked_count}   "
            f"Verify: {telemetry.verifying_count}   "
            f"Unk: {telemetry.unknown_count}"
        )
        cv2.putText(canvas, tracks_line, (x0 + 12, y0 + 92), cv2.FONT_HERSHEY_SIMPLEX, 0.44, COLOR_LOCKED, 1, cv2.LINE_AA)

        if show_hotkeys:
            skel_tag = "ON" if self.show_skeleton else "OFF"
            dbg_tag = "ON" if self.show_debug else "OFF"
            cv2.putText(
                canvas,
                f"[K] Skel:{skel_tag}  [D] Debug:{dbg_tag}  [E] Enroll  [Q] Quit",
                (x0 + 12, y0 + 118),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.38,
                (140, 150, 168),
                1,
                cv2.LINE_AA,
            )

    def render(
        self,
        frame: np.ndarray,
        tracks: List[TrackedPerson],
        decisions: Dict[int, TrackDecision],
        telemetry: FrameTelemetry,
        show_hotkeys: bool = True,
        enroll_prompt_text: Optional[str] = None,
    ) -> np.ndarray:
        """Render complete PoseID frame overlay without mutating the input array."""
        canvas = frame.copy()
        img_h, img_w = canvas.shape[:2]

        for trk in tracks:
            dec = decisions.get(trk.track_id)
            state = dec.state if dec is not None else STATE_VERIFYING
            color = _state_color(state)

            x1, y1, x2, y2 = [int(round(v)) for v in trk.bbox]
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(img_w - 1, x2), min(img_h - 1, y2)

            if self.show_skeleton:
                self.draw_skeleton(canvas, trk.keypoints, color)

            _draw_corner_box(canvas, x1, y1, x2, y2, color, thickness=2)

            if dec is not None:
                conf_str = f"{dec.confidence:.2f}" if dec.confidence > 0 else "--"
                header = f"#{trk.track_id} {dec.label}  {conf_str}  {dec.modality}"
            else:
                header = f"#{trk.track_id} Verifying...  [GATE]"

            (tw, th), baseline = cv2.getTextSize(header, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 1)
            pill_y1 = max(0, y1 - th - 12)
            pill_y2 = pill_y1 + th + 10
            pill_x2 = min(img_w - 1, x1 + tw + 14)
            cv2.rectangle(canvas, (x1, pill_y1), (pill_x2, pill_y2), color, -1)
            text_color = (12, 14, 18) if state != STATE_UNKNOWN else (255, 255, 255)
            cv2.putText(
                canvas,
                header,
                (x1 + 7, pill_y2 - 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52,
                text_color,
                1,
                cv2.LINE_AA,
            )

            if self.show_debug and dec is not None:
                # Draw tight face ROI and 5-point landmarks if present
                if dec.face_bbox is not None:
                    fx1, fy1, fx2, fy2 = dec.face_bbox
                    cv2.rectangle(canvas, (fx1, fy1), (fx2, fy2), color, 1, cv2.LINE_AA)
                elif dec.quality is not None and dec.quality.face_roi is not None:
                    fx1, fy1, fx2, fy2 = dec.quality.face_roi
                    cv2.rectangle(canvas, (fx1, fy1), (fx2, fy2), (120, 130, 145), 1, cv2.LINE_AA)

                if dec.kps5 is not None and np.any(dec.kps5 > 0):
                    for pt in dec.kps5:
                        cv2.circle(canvas, (int(round(pt[0])), int(round(pt[1]))), 2, (0, 255, 255), -1, cv2.LINE_AA)

                if dec.quality is not None:
                    q = dec.quality
                    gate_tag = "PASS" if q.passed else f"SKIP:{q.rejection_reason}"
                    dbg_line = (
                        f"yaw:{q.estimated_yaw_deg:.0f}deg "
                        f"blur:{q.sharpness:.0f} "
                        f"roi:{q.face_width}x{q.face_height} "
                        f"[{gate_tag}]"
                    )
                    (dw, dh), _ = cv2.getTextSize(dbg_line, cv2.FONT_HERSHEY_SIMPLEX, 0.40, 1)
                    dy = min(img_h - 6, y2 + dh + 6)
                    cv2.rectangle(canvas, (x1, dy - dh - 4), (min(img_w - 1, x1 + dw + 10), dy + 4), COLOR_HUD_BG, -1)
                    cv2.putText(canvas, dbg_line, (x1 + 5, dy), cv2.FONT_HERSHEY_SIMPLEX, 0.40, COLOR_MUTED, 1, cv2.LINE_AA)

        self.draw_hud(canvas, telemetry, show_hotkeys=show_hotkeys)

        if enroll_prompt_text is not None:
            banner_w = min(560, img_w - 40)
            bx1 = (img_w - banner_w) // 2
            by1 = img_h - 76
            cv2.rectangle(canvas, (bx1, by1), (bx1 + banner_w, by1 + 56), (18, 22, 30), -1)
            cv2.rectangle(canvas, (bx1, by1), (bx1 + banner_w, by1 + 56), COLOR_VERIFYING, 2, cv2.LINE_AA)
            cv2.putText(
                canvas,
                f"Quick Enroll Name: {enroll_prompt_text}_",
                (bx1 + 14, by1 + 25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.56,
                COLOR_TEXT,
                1,
                cv2.LINE_AA,
            )
            cv2.putText(
                canvas,
                "[ENTER] Capture & Save   [ESC] Cancel",
                (bx1 + 14, by1 + 46),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.40,
                COLOR_MUTED,
                1,
                cv2.LINE_AA,
            )

        return canvas
