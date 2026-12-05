#!/usr/bin/env python3
"""PoseID Enrollment CLI — Guided Webcam Capture & Batch Folder/Video Import."""

from __future__ import annotations

import argparse
import logging
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import cv2
import numpy as np

from src.config import PoseIDConfig, load_config
from src.identity_engine import FaceExtractionResult, IdentityEngine
from src.perception import PosePerception, ThreadedVideoCapture
from src.quality_gate import QualityGate, QualityResult
from src.registry import ConflictInfo, EmbeddingRegistry, PersonSummary

logger = logging.getLogger("poseid.enroll")

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tiff"}
VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"}


def is_diverse_embedding(
    candidate: np.ndarray,
    collected: Sequence[np.ndarray],
    max_cosine: float = 0.985,
) -> bool:
    """Reject near-identical consecutive samples to preserve multi-angle diversity."""
    if not collected:
        return True
    mat = np.stack(collected, axis=0)
    sims = mat @ candidate
    return float(np.max(sims)) < max_cosine


def extract_clean_face_from_image(
    frame: np.ndarray,
    quality_gate: QualityGate,
    identity_engine: IdentityEngine,
    perception: Optional[PosePerception] = None,
    upload_mode: bool = False,
) -> Tuple[Optional[FaceExtractionResult], Optional[QualityResult]]:
    """Run pose-guided (or direct SCRFD fallback) quality gate + 5-pt ArcFace extraction."""
    if frame is None or frame.size == 0:
        return None, None

    work_img = frame
    if upload_mode:
        h, w = work_img.shape[:2]
        max_dim = max(h, w)
        if max_dim > 1280:
            scale = 1280.0 / float(max_dim)
            work_img = cv2.resize(
                work_img,
                (max(2, int(round(w * scale))), max(2, int(round(h * scale)))),
                interpolation=cv2.INTER_AREA,
            )
        upload_cfg = quality_gate.cfg.model_copy(
            update={
                "min_face_width": min(quality_gate.cfg.min_face_width, 40),
                "min_face_height": min(quality_gate.cfg.min_face_height, 40),
                "min_laplacian_var": min(quality_gate.cfg.min_laplacian_var, 25.0),
                "max_yaw_degrees": max(quality_gate.cfg.max_yaw_degrees, 52.0),
                "min_frontality_score": min(quality_gate.cfg.min_frontality_score, 0.25),
            }
        )
        active_gate = QualityGate(upload_cfg)
    else:
        active_gate = quality_gate

    last_quality: Optional[QualityResult] = None
    fallback_qualities: List[QualityResult] = []
    if perception is not None:
        persons = perception.detect_single(work_img)
        if persons:
            # Pick the largest/most prominent person in frame
            persons.sort(
                key=lambda p: float((p.bbox[2] - p.bbox[0]) * (p.bbox[3] - p.bbox[1])),
                reverse=True,
            )
            for person in persons:
                q_res = active_gate.evaluate(work_img, person.bbox, person.keypoints)
                last_quality = q_res
                if not q_res.passed:
                    continue
                face_res = identity_engine.extract_face_embedding(
                    work_img,
                    head_crop_roi=q_res.head_crop_roi,
                    quality_gate=active_gate,
                    expected_anchors=q_res.face_anchors,
                    quality_sink=fallback_qualities,
                )
                if face_res is not None:
                    return face_res, (face_res.quality or q_res)

    # Fallback for tightly cropped portrait images or portraits where pose keypoints are partial
    face_res = identity_engine.extract_face_embedding(
        work_img,
        head_crop_roi=None,
        quality_gate=active_gate,
        quality_sink=fallback_qualities,
    )
    if face_res is not None:
        return face_res, face_res.quality
    return None, (fallback_qualities[-1] if fallback_qualities else last_quality)


def _build_stage_plan(target_samples: int) -> List[Tuple[str, str, int]]:
    """Split target samples across 4 guided head-pose stages."""
    q1 = max(1, target_samples // 4)
    q2 = max(1, target_samples // 4)
    q3 = max(1, target_samples // 4)
    q4 = max(1, target_samples - (q1 + q2 + q3))
    return [
        ("center", "Look CENTER at camera", q1),
        ("left", "Turn head SLIGHT LEFT", q2),
        ("right", "Turn head SLIGHT RIGHT", q3),
        ("up_down", "Tilt head SLIGHT UP / DOWN", q4),
    ]


def _draw_enroll_overlay(
    frame: np.ndarray,
    name: str,
    stage_label: str,
    collected_count: int,
    target_count: int,
    quality: Optional[QualityResult],
    face_res: Optional[FaceExtractionResult],
) -> np.ndarray:
    canvas = frame.copy()
    h, w = canvas.shape[:2]

    # Top guided banner
    cv2.rectangle(canvas, (0, 0), (w, 86), (11, 12, 16), -1)
    cv2.putText(
        canvas,
        f"PoseID Enrollment: {name}   ({collected_count}/{target_count} clean samples)",
        (18, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.66,
        (240, 244, 248),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        f"PROMPT: {stage_label}   |   [SPACE] Capture   [Q] Abort",
        (18, 60),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (16, 185, 129),
        1,
        cv2.LINE_AA,
    )

    # Progress bar
    bar_w = int(w * (collected_count / max(target_count, 1)))
    cv2.rectangle(canvas, (0, 82), (w, 86), (38, 42, 52), -1)
    cv2.rectangle(canvas, (0, 82), (bar_w, 86), (16, 185, 129), -1)

    if face_res is not None:
        fx1, fy1, fx2, fy2 = face_res.face_bbox
        cv2.rectangle(canvas, (fx1, fy1), (fx2, fy2), (16, 185, 129), 2, cv2.LINE_AA)
        for pt in face_res.kps5:
            cv2.circle(canvas, (int(round(pt[0])), int(round(pt[1]))), 2, (0, 255, 255), -1, cv2.LINE_AA)
    elif quality is not None and quality.face_roi is not None:
        fx1, fy1, fx2, fy2 = quality.face_roi
        color = (16, 185, 129) if quality.passed else (77, 42, 255)
        cv2.rectangle(canvas, (fx1, fy1), (fx2, fy2), color, 2, cv2.LINE_AA)

    if quality is not None:
        status = "QUALITY OK" if quality.passed else f"FILTERED ({quality.rejection_reason})"
        col = (16, 185, 129) if quality.passed else (11, 158, 245)
        info = f"{status} | Yaw:{quality.estimated_yaw_deg:.0f}deg | Sharp:{quality.sharpness:.0f} | ROI:{quality.face_width}x{quality.face_height}"
        cv2.rectangle(canvas, (12, h - 40), (min(w - 12, 660), h - 10), (11, 12, 16), -1)
        cv2.putText(canvas, info, (20, h - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.48, col, 1, cv2.LINE_AA)

    return canvas


def _handle_conflicts(
    conflicts: List[ConflictInfo],
    name: str,
    force: bool,
    interactive: bool,
) -> bool:
    if not conflicts:
        return True
    print("\n[CONFLICT WARNING] Newly captured embeddings closely match existing identities:")
    for c in conflicts:
        print(f"  - {c.name} (id={c.person_id}) | cosine_similarity={c.similarity:.4f}")
    if force:
        print("Proceeding because --force was specified.")
        return True
    if not interactive:
        print("Aborting enrollment due to conflict (pass --force to override).")
        return False
    reply = input(f"Enroll '{name}' anyway? [y/N]: ").strip().lower()
    return reply in {"y", "yes"}


def enroll_webcam(
    cfg: PoseIDConfig,
    name: str,
    registry: EmbeddingRegistry,
    perception: PosePerception,
    quality_gate: QualityGate,
    identity_engine: IdentityEngine,
    source_override: Optional[Union[int, str]] = None,
    target_samples: Optional[int] = None,
    force: bool = False,
) -> Optional[PersonSummary]:
    """Interactive guided webcam enrollment capturing multi-angle quality-filtered embeddings."""
    target = target_samples or cfg.enrollment.target_samples
    stages = _build_stage_plan(target)

    collected_embs: List[np.ndarray] = []
    collected_tags: List[str] = []
    collected_quals: List[float] = []

    stage_idx = 0
    stage_count = 0
    last_capture_ts = 0.0

    cap = ThreadedVideoCapture(cfg.source, source_override=source_override).start()
    try:
        while stage_idx < len(stages):
            pkt = cap.read(timeout_sec=1.0)
            if pkt is None:
                if cap.eof:
                    break
                continue

            tag, prompt_text, stage_quota = stages[stage_idx]
            face_res, q_res = extract_clean_face_from_image(
                pkt.frame,
                quality_gate=quality_gate,
                identity_engine=identity_engine,
                perception=perception,
            )

            canvas = _draw_enroll_overlay(
                pkt.frame,
                name=name,
                stage_label=prompt_text,
                collected_count=len(collected_embs),
                target_count=target,
                quality=q_res,
                face_res=face_res,
            )
            cv2.imshow("PoseID — Guided Enrollment", canvas)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q") or key == 27:
                print("Enrollment cancelled by user.")
                return None

            now = time.time()
            manual_trigger = (key == ord(" "))
            auto_ready = (now - last_capture_ts) >= cfg.enrollment.sample_interval_sec

            if face_res is not None and (manual_trigger or auto_ready):
                if manual_trigger or is_diverse_embedding(
                    face_res.embedding,
                    collected_embs,
                    max_cosine=cfg.enrollment.min_pose_diversity_cosine_max,
                ):
                    collected_embs.append(face_res.embedding)
                    collected_tags.append(tag)
                    collected_quals.append(q_res.quality_score if q_res else 1.0)
                    last_capture_ts = now
                    stage_count += 1
                    logger.info("[%s] Captured sample %d/%d (stage=%s)", name, len(collected_embs), target, tag)
                    if stage_count >= stage_quota:
                        stage_idx += 1
                        stage_count = 0
    finally:
        cap.stop()
        cv2.destroyAllWindows()

    if len(collected_embs) < cfg.enrollment.min_samples:
        print(
            f"Enrollment failed: collected only {len(collected_embs)} clean samples "
            f"(minimum required: {cfg.enrollment.min_samples})."
        )
        return None

    emb_matrix = np.stack(collected_embs, axis=0)
    conflicts = registry.check_conflicts(emb_matrix, exclude_name=name)
    if not _handle_conflicts(conflicts, name=name, force=force, interactive=True):
        return None

    summary = registry.register_person(
        name=name,
        embeddings=emb_matrix,
        angle_tags=collected_tags,
        quality_scores=collected_quals,
        append_if_exists=True,
    )
    print(f"Enrolled '{summary.name}' (id={summary.person_id}) with {len(collected_embs)} new embeddings (total={summary.sample_count}).")
    return summary


def enroll_folder(
    cfg: PoseIDConfig,
    name: str,
    input_path: Path,
    registry: EmbeddingRegistry,
    perception: Optional[PosePerception],
    quality_gate: QualityGate,
    identity_engine: IdentityEngine,
    force: bool = False,
    interactive: bool = True,
) -> Optional[PersonSummary]:
    """Batch-import images and/or video clips for one person with quality filtering."""
    if not input_path.exists():
        raise FileNotFoundError(f"Enrollment path not found: {input_path}")

    files: List[Path] = []
    if input_path.is_file():
        files = [input_path]
    else:
        for p in sorted(input_path.rglob("*")):
            if p.is_file() and p.suffix.lower() in (IMAGE_EXTS | VIDEO_EXTS):
                files.append(p)

    if not files:
        print(f"No supported image/video files found under {input_path}")
        return None

    collected_embs: List[np.ndarray] = []
    collected_tags: List[str] = []
    collected_quals: List[float] = []
    rejections: Counter = Counter()

    for fpath in files:
        suffix = fpath.suffix.lower()
        if suffix in IMAGE_EXTS:
            img = cv2.imread(str(fpath))
            if img is None:
                rejections["unreadable_image"] += 1
                continue
            face_res, q_res = extract_clean_face_from_image(img, quality_gate, identity_engine, perception)
            if face_res is None:
                reason = q_res.rejection_reason if (q_res and q_res.rejection_reason) else "no_clean_face"
                rejections[reason] += 1
                continue
            collected_embs.append(face_res.embedding)
            collected_tags.append("batch_img")
            collected_quals.append(q_res.quality_score if q_res else 1.0)
        elif suffix in VIDEO_EXTS:
            vcap = cv2.VideoCapture(str(fpath))
            frame_i = 0
            stride = cfg.enrollment.video_frame_stride
            while vcap.isOpened():
                ok, frame = vcap.read()
                if not ok or frame is None:
                    break
                if frame_i % stride == 0:
                    face_res, q_res = extract_clean_face_from_image(frame, quality_gate, identity_engine, perception)
                    if face_res is not None and is_diverse_embedding(
                        face_res.embedding,
                        collected_embs,
                        max_cosine=cfg.enrollment.min_pose_diversity_cosine_max,
                    ):
                        collected_embs.append(face_res.embedding)
                        collected_tags.append("batch_vid")
                        collected_quals.append(q_res.quality_score if q_res else 1.0)
                    elif face_res is None:
                        reason = q_res.rejection_reason if (q_res and q_res.rejection_reason) else "no_clean_face"
                        rejections[reason] += 1
                frame_i += 1
            vcap.release()

    print(f"\n[{name}] Accepted: {len(collected_embs)} | Rejected: {sum(rejections.values())} {dict(rejections)}")
    if not collected_embs:
        print(f"Skipping '{name}': no clean faces passed the Quality Gate.")
        return None

    emb_matrix = np.stack(collected_embs, axis=0)
    conflicts = registry.check_conflicts(emb_matrix, exclude_name=name)
    if not _handle_conflicts(conflicts, name=name, force=force, interactive=interactive):
        return None

    summary = registry.register_person(
        name=name,
        embeddings=emb_matrix,
        angle_tags=collected_tags,
        quality_scores=collected_quals,
        append_if_exists=True,
    )
    print(f"Registered '{summary.name}' (id={summary.person_id}) | total_templates={summary.sample_count}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="PoseID Enrollment Tool (Live Webcam + Batch Folder)")
    parser.add_argument("--config", type=str, default=None, help="Path to config.yaml")
    parser.add_argument("--mode", choices=["webcam", "folder"], default="webcam", help="Enrollment mode")
    parser.add_argument("--name", type=str, default=None, help="Person name to enroll")
    parser.add_argument("--input", type=str, default=None, help="Folder/video/image path for folder mode")
    parser.add_argument("--batch-root", type=str, default=None, help="Root folder containing <person_name>/ subdirs")
    parser.add_argument("--source", type=str, default=None, help="Override camera index or RTSP URL for webcam mode")
    parser.add_argument("--samples", type=int, default=None, help="Target clean embeddings per person (default 12)")
    parser.add_argument("--force", action="store_true", help="Proceed even if duplicate/conflict warning triggers")
    parser.add_argument("--no-pose", action="store_true", help="Skip YOLO-Pose during tight-portrait folder import")
    parser.add_argument("--list", action="store_true", help="List all enrolled identities in the registry")
    parser.add_argument("--delete", type=str, default=None, help="Delete an enrolled person by name or person_id")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    cfg = load_config(args.config)
    registry = EmbeddingRegistry(cfg.registry, base_dir=cfg.base_dir)

    if args.list:
        persons = registry.list_persons()
        if not persons:
            print("Registry is empty.")
        else:
            print(f"Registry ({registry.backend_name}, {len(persons)} persons):")
            for p in persons:
                print(f"  - {p.name:24s} | id={p.person_id} | samples={p.sample_count}")
        return

    if args.delete:
        deleted = registry.delete_person(args.delete)
        print(f"Deleted '{args.delete}'." if deleted else f"Person '{args.delete}' not found.")
        return

    if args.batch_root:
        root = Path(args.batch_root)
        if not root.is_dir():
            print(f"Batch root directory not found: {root}", file=sys.stderr)
            sys.exit(1)
        quality_gate = QualityGate(cfg.quality_gate)
        identity_engine = IdentityEngine(cfg, load_reid=False)
        perception = None if args.no_pose else PosePerception(cfg)

        subdirs = sorted([d for d in root.iterdir() if d.is_dir() and not d.name.startswith(".")])
        if not subdirs:
            print(f"No person subdirectories found in {root}")
            sys.exit(1)
        for person_dir in subdirs:
            enroll_folder(
                cfg=cfg,
                name=person_dir.name,
                input_path=person_dir,
                registry=registry,
                perception=perception,
                quality_gate=quality_gate,
                identity_engine=identity_engine,
                force=args.force,
                interactive=False,
            )
        return

    if not args.name:
        parser.error("--name is required unless using --batch-root, --list, or --delete.")

    quality_gate = QualityGate(cfg.quality_gate)
    identity_engine = IdentityEngine(cfg, load_reid=False)

    if args.mode == "webcam":
        perception = PosePerception(cfg)
        enroll_webcam(
            cfg=cfg,
            name=args.name,
            registry=registry,
            perception=perception,
            quality_gate=quality_gate,
            identity_engine=identity_engine,
            source_override=args.source,
            target_samples=args.samples,
            force=args.force,
        )
    else:
        if not args.input:
            parser.error("--input is required when --mode folder is selected.")
        perception = None if args.no_pose else PosePerception(cfg)
        enroll_folder(
            cfg=cfg,
            name=args.name,
            input_path=Path(args.input),
            registry=registry,
            perception=perception,
            quality_gate=quality_gate,
            identity_engine=identity_engine,
            force=args.force,
            interactive=True,
        )


if __name__ == "__main__":
    main()
