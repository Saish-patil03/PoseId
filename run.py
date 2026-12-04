#!/usr/bin/env python3
"""PoseID High-FPS Native OpenCV Inference Runner."""

from __future__ import annotations

import argparse
import logging
import sys
import time
from typing import List, Optional

import cv2
import numpy as np

from enroll import extract_clean_face_from_image, is_diverse_embedding
from src import PoseIDPipeline, PoseIDVisualizer, ThreadedVideoCapture, load_config

logger = logging.getLogger("poseid.run")


def _quick_enroll_capture(
    pipeline: PoseIDPipeline,
    cap: ThreadedVideoCapture,
    name: str,
    first_frame: np.ndarray,
    num_samples: int = 5,
) -> None:
    """Collect a small burst of clean quality-gated embeddings and enroll into registry."""
    embs: List[np.ndarray] = []
    quals: List[float] = []
    tags: List[str] = []

    candidates = [first_frame]
    deadline = time.time() + 1.5
    while len(embs) < num_samples and time.time() < deadline:
        frame = candidates.pop(0) if candidates else None
        if frame is None:
            pkt = cap.read(timeout_sec=0.25)
            if pkt is None:
                continue
            frame = pkt.frame

        face_res, q_res = extract_clean_face_from_image(
            frame,
            quality_gate=pipeline.quality_gate,
            identity_engine=pipeline.identity_engine,
            perception=pipeline.perception,
        )
        if face_res is not None and is_diverse_embedding(face_res.embedding, embs, max_cosine=0.992):
            embs.append(face_res.embedding)
            quals.append(q_res.quality_score if q_res else 1.0)
            tags.append("quick_enroll")

    if not embs:
        logger.warning("Quick-enroll '%s' aborted: no clean frontal face passed Quality Gate.", name)
        return

    emb_mat = np.stack(embs, axis=0)
    conflicts = pipeline.registry.check_conflicts(emb_mat, exclude_name=name)
    if conflicts:
        top = conflicts[0]
        logger.warning(
            "Conflict detected for '%s': matches existing '%s' (similarity=%.3f). "
            "Skipping automatic overwrite; use enroll.py --force to override.",
            name,
            top.name,
            top.similarity,
        )
        return

    summary = pipeline.registry.register_person(
        name=name,
        embeddings=emb_mat,
        angle_tags=tags,
        quality_scores=quals,
        append_if_exists=True,
    )
    pipeline.matcher.reset_unknown_tracks()
    logger.info("Quick-enrolled '%s' (%d samples, total=%d).", summary.name, len(embs), summary.sample_count)


def main() -> None:
    parser = argparse.ArgumentParser(description="PoseID Real-Time OpenCV Runner")
    parser.add_argument("--config", type=str, default=None, help="Path to config.yaml")
    parser.add_argument("--source", type=str, default=None, help="Webcam index (0), RTSP URL, or video path")
    parser.add_argument("--device", choices=["auto", "cuda", "mps", "cpu"], default=None, help="Compute device override")
    parser.add_argument("--pose-model", type=str, default=None, help="YOLO-Pose model override (e.g. yolo11n-pose.pt)")
    parser.add_argument("--no-display", action="store_true", help="Run headless without OpenCV GUI window")
    parser.add_argument("--save-video", type=str, default=None, help="Optional path to save annotated MP4 output")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    cfg = load_config(args.config)
    if args.device is not None:
        cfg.device.preferred = args.device
    if args.pose_model is not None:
        cfg.perception.pose_model = args.pose_model

    pipeline = PoseIDPipeline(cfg)
    visualizer = PoseIDVisualizer(
        show_skeleton=cfg.visualization.show_skeleton,
        show_debug=cfg.visualization.show_debug,
        keypoint_conf=cfg.quality_gate.min_keypoint_conf,
    )

    writer: Optional[cv2.VideoWriter] = None
    enroll_typing = False
    enroll_name_buf = ""

    cap = ThreadedVideoCapture(cfg.source, source_override=args.source).start()
    logger.info(
        "Started PoseID | source=%r | device=%s | registry=%d persons (%s) | reid=%s",
        cap.source,
        pipeline.perception.device,
        len(pipeline.registry.list_persons()),
        pipeline.registry.backend_name,
        pipeline.identity_engine.reid_backbone_name,
    )

    try:
        while True:
            pkt = cap.read(timeout_sec=1.0)
            if pkt is None:
                if cap.eof:
                    logger.info("Reached end of video stream.")
                    break
                if not args.no_display:
                    if (cv2.waitKey(10) & 0xFF) == ord("q"):
                        break
                continue

            step = pipeline.process_frame(
                frame=pkt.frame,
                frame_idx=pkt.frame_idx,
                timestamp=pkt.timestamp,
                capture_ms=pkt.capture_ms,
            )

            annotated = visualizer.render(
                frame=step.frame,
                tracks=step.tracks,
                decisions=step.decisions,
                telemetry=step.telemetry,
                show_hotkeys=not args.no_display,
                enroll_prompt_text=enroll_name_buf if enroll_typing else None,
            )

            if args.save_video:
                if writer is None:
                    h, w = annotated.shape[:2]
                    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                    writer = cv2.VideoWriter(args.save_video, fourcc, max(1.0, float(cfg.source.fps)), (w, h))
                writer.write(annotated)

            if args.no_display:
                if pkt.frame_idx % 30 == 0:
                    logger.info(
                        "frame=%d | fps=%.1f | tracks=%d | locked=%d | unknown=%d",
                        pkt.frame_idx,
                        step.telemetry.fps,
                        step.telemetry.active_tracks,
                        step.telemetry.locked_count,
                        step.telemetry.unknown_count,
                    )
                continue

            disp = annotated
            max_w = cfg.visualization.max_display_width
            if disp.shape[1] > max_w:
                scale = max_w / float(disp.shape[1])
                disp = cv2.resize(disp, (max_w, int(round(disp.shape[0] * scale))), interpolation=cv2.INTER_AREA)

            cv2.imshow(cfg.visualization.window_name, disp)
            key = cv2.waitKey(1) & 0xFF

            if enroll_typing:
                if key == 27:  # ESC cancels quick-enroll
                    enroll_typing = False
                    enroll_name_buf = ""
                elif key in (10, 13):  # Enter confirms quick-enroll
                    clean_name = enroll_name_buf.strip()
                    enroll_typing = False
                    enroll_name_buf = ""
                    if clean_name:
                        _quick_enroll_capture(pipeline, cap, clean_name, pkt.frame)
                elif key in (8, 127):  # Backspace
                    enroll_name_buf = enroll_name_buf[:-1]
                elif 32 <= key <= 126 and len(enroll_name_buf) < 32:
                    enroll_name_buf += chr(key)
                continue

            if key == ord("q") or key == 27:
                break
            elif key == ord("k"):
                visualizer.show_skeleton = not visualizer.show_skeleton
                logger.info("Skeleton overlay: %s", "ON" if visualizer.show_skeleton else "OFF")
            elif key == ord("d"):
                visualizer.show_debug = not visualizer.show_debug
                logger.info("Debug metrics: %s", "ON" if visualizer.show_debug else "OFF")
            elif key == ord("e"):
                enroll_typing = True
                enroll_name_buf = ""
    except KeyboardInterrupt:
        logger.info("Interrupted by user.")
    finally:
        cap.stop()
        if writer is not None:
            writer.release()
        if not args.no_display:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
