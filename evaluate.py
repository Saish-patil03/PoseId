#!/usr/bin/env python3
"""PoseID Evaluation & Threshold Calibration Suite (Accuracy, Precision/Recall/F1, FAR/FRR, Latency)."""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from enroll import IMAGE_EXTS, extract_clean_face_from_image
from src import PoseIDPipeline, ThreadedVideoCapture, load_config
from src.identity_engine import IdentityEngine
from src.perception import PosePerception
from src.quality_gate import QualityGate
from src.registry import EmbeddingRegistry, SearchScores

logger = logging.getLogger("poseid.evaluate")

UNKNOWN_ALIASES = {"unknown", "_unknown", "impostor", "impostors", "negatives"}


@dataclass
class ProbeSample:
    """Single evaluated probe holding ground truth and top-2 registry scores."""

    probe_id: str
    ground_truth: str            # Person name or "Unknown"
    is_genuine: bool             # True if ground_truth exists in enrolled registry
    scores: SearchScores


@dataclass
class ThresholdMetrics:
    """Metrics evaluated at a specific cosine similarity threshold."""

    threshold: float
    margin_delta: float
    accuracy: float
    precision: float
    recall: float
    f1: float
    far: float                   # False Acceptance Rate
    frr: float                   # False Rejection Rate
    wrong_id_rate: float
    total_probes: int
    genuine_probes: int
    impostor_probes: int


@dataclass
class LatencySummary:
    """Per-stage latency statistics (mean & p95 in milliseconds)."""

    frames_evaluated: int
    capture_ms_mean: float
    pose_ms_mean: float
    gate_ms_mean: float
    face_ms_mean: float
    reid_ms_mean: float
    total_ms_mean: float
    total_ms_p95: float
    effective_fps: float


def compute_box_iou(box_a: Sequence[float], box_b: Sequence[float]) -> float:
    ax1, ay1, ax2, ay2 = [float(v) for v in box_a]
    bx1, by1, bx2, by2 = [float(v) for v in box_b]
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    denom = area_a + area_b - inter
    return float(inter / denom) if denom > 0.0 else 0.0


def predict_from_scores(scores: SearchScores, threshold: float, margin_delta: float) -> str:
    """Apply PoseID Dual-Check decision rule on precomputed top-2 person scores."""
    if scores.best_person_id is None or scores.best_name is None:
        return "Unknown"
    margin_ok = True if scores.num_persons == 1 else (scores.margin >= margin_delta)
    if scores.sim_1 >= threshold and margin_ok:
        return scores.best_name
    return "Unknown"


def evaluate_threshold_sweep(
    probes: Sequence[ProbeSample],
    thresholds: Sequence[float],
    margin_delta: float,
) -> List[ThresholdMetrics]:
    """Compute Accuracy, Macro Precision/Recall/F1, FAR, and FRR across thresholds."""
    results: List[ThresholdMetrics] = []
    if not probes:
        return results

    genuine_list = [p for p in probes if p.is_genuine]
    impostor_list = [p for p in probes if not p.is_genuine]

    for thresh in thresholds:
        correct = 0
        false_accepts_impostor = 0
        false_rejects_genuine = 0
        wrong_id_genuine = 0

        # Track per-class TP / FP / FN across all observed labels
        labels_set = set()
        tp: Dict[str, int] = defaultdict(int)
        fp: Dict[str, int] = defaultdict(int)
        fn: Dict[str, int] = defaultdict(int)

        for probe in probes:
            gt = probe.ground_truth
            pred = predict_from_scores(probe.scores, threshold=float(thresh), margin_delta=margin_delta)
            labels_set.add(gt)
            labels_set.add(pred)

            if pred == gt:
                correct += 1
                tp[gt] += 1
            else:
                fp[pred] += 1
                fn[gt] += 1

            if probe.is_genuine:
                if pred == "Unknown":
                    false_rejects_genuine += 1
                elif pred != gt:
                    wrong_id_genuine += 1
            else:
                if pred != "Unknown":
                    false_accepts_impostor += 1

        # Macro Precision, Recall, F1 across ground-truth classes (excluding unrepresented noise if zero support)
        eval_classes = sorted({p.ground_truth for p in probes})
        precisions: List[float] = []
        recalls: List[float] = []
        f1s: List[float] = []
        for cls_name in eval_classes:
            c_tp = tp[cls_name]
            c_fp = fp[cls_name]
            c_fn = fn[cls_name]
            p_val = c_tp / (c_tp + c_fp) if (c_tp + c_fp) > 0 else 0.0
            r_val = c_tp / (c_tp + c_fn) if (c_tp + c_fn) > 0 else 0.0
            f1_val = (2.0 * p_val * r_val / (p_val + r_val)) if (p_val + r_val) > 0 else 0.0
            precisions.append(p_val)
            recalls.append(r_val)
            f1s.append(f1_val)

        n_total = len(probes)
        n_gen = len(genuine_list)
        n_imp = len(impostor_list)

        # Open-set FAR combines impostor false acceptances + wrong-ID misidentifications
        if n_imp > 0:
            far = (false_accepts_impostor + wrong_id_genuine) / float(n_imp + n_gen)
            if false_accepts_impostor > 0:
                far = max(far, false_accepts_impostor / float(n_imp))
        elif n_gen > 0:
            far = wrong_id_genuine / float(n_gen)
        else:
            far = 0.0

        frr = (false_rejects_genuine / float(n_gen)) if n_gen > 0 else 0.0
        wrong_id_rate = (wrong_id_genuine / float(n_gen)) if n_gen > 0 else 0.0

        results.append(
            ThresholdMetrics(
                threshold=round(float(thresh), 4),
                margin_delta=round(float(margin_delta), 4),
                accuracy=correct / float(n_total),
                precision=float(np.mean(precisions)) if precisions else 0.0,
                recall=float(np.mean(recalls)) if recalls else 0.0,
                f1=float(np.mean(f1s)) if f1s else 0.0,
                far=far,
                frr=frr,
                wrong_id_rate=wrong_id_rate,
                total_probes=n_total,
                genuine_probes=n_gen,
                impostor_probes=n_imp,
            )
        )

    return results


def _evaluate_folder(
    test_dir: Path,
    registry: EmbeddingRegistry,
    perception: Optional[PosePerception],
    quality_gate: QualityGate,
    identity_engine: IdentityEngine,
) -> Tuple[List[ProbeSample], LatencySummary, Dict[str, int]]:
    if not test_dir.is_dir():
        raise FileNotFoundError(f"Test directory not found: {test_dir}")

    enrolled_names = {p.name.lower(): p.name for p in registry.list_persons()}
    probes: List[ProbeSample] = []
    skipped_stats: Dict[str, int] = defaultdict(int)

    pose_lat: List[float] = []
    gate_lat: List[float] = []
    face_lat: List[float] = []
    total_lat: List[float] = []

    subdirs = sorted([d for d in test_dir.iterdir() if d.is_dir() and not d.name.startswith(".")])
    for person_dir in subdirs:
        raw_label = person_dir.name.strip()
        if raw_label.lower() in UNKNOWN_ALIASES or raw_label.lower() not in enrolled_names:
            gt_label = "Unknown"
            is_genuine = False
        else:
            gt_label = enrolled_names[raw_label.lower()]
            is_genuine = True

        for fpath in sorted(person_dir.rglob("*")):
            if not fpath.is_file() or fpath.suffix.lower() not in IMAGE_EXTS:
                continue
            img = cv2.imread(str(fpath))
            if img is None:
                skipped_stats["unreadable"] += 1
                continue

            t0 = time.perf_counter()
            t_pose0 = time.perf_counter()
            if perception is not None:
                _ = perception.detect_single(img)
            pose_ms = (time.perf_counter() - t_pose0) * 1000.0 if perception is not None else 0.0

            face_res, q_res = extract_clean_face_from_image(
                img,
                quality_gate=quality_gate,
                identity_engine=identity_engine,
                perception=perception,
            )
            tot_ms = (time.perf_counter() - t0) * 1000.0

            if face_res is None:
                reason = q_res.rejection_reason if (q_res and q_res.rejection_reason) else "no_clean_face"
                skipped_stats[reason] += 1
                continue

            scores = registry.search_top_persons(face_res.embedding)
            probes.append(
                ProbeSample(
                    probe_id=str(fpath.relative_to(test_dir)),
                    ground_truth=gt_label,
                    is_genuine=is_genuine,
                    scores=scores,
                )
            )
            pose_lat.append(pose_ms)
            gate_lat.append(q_res.gate_ms if q_res else 0.0)
            face_lat.append(face_res.face_ms)
            total_lat.append(tot_ms)

    n = len(total_lat)
    mean_tot = float(np.mean(total_lat)) if n else 0.0
    lat_summary = LatencySummary(
        frames_evaluated=n,
        capture_ms_mean=0.0,
        pose_ms_mean=float(np.mean(pose_lat)) if n else 0.0,
        gate_ms_mean=float(np.mean(gate_lat)) if n else 0.0,
        face_ms_mean=float(np.mean(face_lat)) if n else 0.0,
        reid_ms_mean=0.0,
        total_ms_mean=mean_tot,
        total_ms_p95=float(np.percentile(total_lat, 95)) if n else 0.0,
        effective_fps=(1000.0 / mean_tot) if mean_tot > 0 else 0.0,
    )
    return probes, lat_summary, dict(skipped_stats)


def _load_video_annotations(ann_path: Path) -> Dict[int, List[Tuple[str, Optional[List[float]]]]]:
    """Parse segment or frame-indexed JSON annotations into frame_idx -> [(person, bbox)]."""
    with ann_path.open("r", encoding="utf-8") as fh:
        data = json.load(fh)

    frame_map: Dict[int, List[Tuple[str, Optional[List[float]]]]] = defaultdict(list)
    for seg in data.get("segments", []):
        person = str(seg["person"])
        bbox = seg.get("bbox")
        for f_idx in range(int(seg["start_frame"]), int(seg["end_frame"]) + 1):
            frame_map[f_idx].append((person, bbox))

    for f_key, entries in data.get("frames", {}).items():
        f_idx = int(f_key)
        for item in entries:
            frame_map[f_idx].append((str(item["person"]), item.get("bbox")))

    return frame_map


def _evaluate_video(
    video_path: Path,
    annotations_path: Optional[Path],
    pipeline: PoseIDPipeline,
) -> Tuple[List[ProbeSample], LatencySummary, Optional[ThresholdMetrics]]:
    """Run full 4-stage pipeline on annotated video and collect stage latencies + metrics."""
    cfg = pipeline.cfg
    enrolled_names = {p.name.lower(): p.name for p in pipeline.registry.list_persons()}
    ann_map = _load_video_annotations(annotations_path) if annotations_path is not None else {}

    cap = ThreadedVideoCapture(cfg.source, source_override=str(video_path)).start()
    cap_lat: List[float] = []
    pose_lat: List[float] = []
    gate_lat: List[float] = []
    face_lat: List[float] = []
    reid_lat: List[float] = []
    total_lat: List[float] = []

    probes: List[ProbeSample] = []
    e2e_gt: List[str] = []
    e2e_pred: List[str] = []
    e2e_is_gen: List[bool] = []

    try:
        while True:
            pkt = cap.read(timeout_sec=1.0)
            if pkt is None:
                if cap.eof:
                    break
                continue

            step = pipeline.process_frame(
                frame=pkt.frame,
                frame_idx=pkt.frame_idx,
                timestamp=pkt.timestamp,
                capture_ms=pkt.capture_ms,
            )
            t = step.telemetry
            cap_lat.append(t.capture_ms)
            pose_lat.append(t.pose_ms)
            gate_lat.append(t.gate_ms)
            face_lat.append(t.face_ms)
            reid_lat.append(t.reid_ms)
            total_lat.append(t.total_ms)

            # Frame index in annotations may be 0-based or 1-based; check pkt.frame_idx - 1 then pkt.frame_idx
            gt_items = ann_map.get(pkt.frame_idx - 1) or ann_map.get(pkt.frame_idx) or []
            if gt_items and step.tracks:
                for raw_gt, gt_bbox in gt_items:
                    if raw_gt.lower() in UNKNOWN_ALIASES or raw_gt.lower() not in enrolled_names:
                        gt_label = "Unknown"
                        is_gen = False
                    else:
                        gt_label = enrolled_names[raw_gt.lower()]
                        is_gen = True

                    matched_trk = None
                    if gt_bbox is not None:
                        best_iou = 0.0
                        for trk in step.tracks:
                            iou = compute_box_iou(trk.bbox, gt_bbox)
                            if iou > best_iou:
                                best_iou = iou
                                matched_trk = trk
                        if best_iou < 0.25:
                            matched_trk = None
                    else:
                        matched_trk = max(
                            step.tracks,
                            key=lambda tr: float((tr.bbox[2] - tr.bbox[0]) * (tr.bbox[3] - tr.bbox[1])),
                        )

                    if matched_trk is None:
                        continue

                    dec = step.decisions.get(matched_trk.track_id)
                    if dec is not None and dec.state != "VERIFYING":
                        e2e_gt.append(gt_label)
                        e2e_pred.append("Unknown" if dec.state == "UNKNOWN" else dec.label)
                        e2e_is_gen.append(is_gen)

                    # Extract single-frame face scores for threshold sweep calibration
                    q_res = pipeline.quality_gate.evaluate(pkt.frame, matched_trk.bbox, matched_trk.keypoints)
                    if q_res.passed:
                        face_res = pipeline.identity_engine.extract_face_embedding(
                            pkt.frame,
                            head_crop_roi=q_res.head_crop_roi,
                            quality_gate=pipeline.quality_gate,
                            expected_anchors=q_res.face_anchors,
                        )
                        if face_res is not None:
                            scores = pipeline.registry.search_top_persons(face_res.embedding)
                            probes.append(
                                ProbeSample(
                                    probe_id=f"frame_{pkt.frame_idx}_trk_{matched_trk.track_id}",
                                    ground_truth=gt_label,
                                    is_genuine=is_gen,
                                    scores=scores,
                                )
                            )
    finally:
        cap.stop()

    n = len(total_lat)
    mean_tot = float(np.mean(total_lat)) if n else 0.0
    lat_summary = LatencySummary(
        frames_evaluated=n,
        capture_ms_mean=float(np.mean(cap_lat)) if n else 0.0,
        pose_ms_mean=float(np.mean(pose_lat)) if n else 0.0,
        gate_ms_mean=float(np.mean(gate_lat)) if n else 0.0,
        face_ms_mean=float(np.mean(face_lat)) if n else 0.0,
        reid_ms_mean=float(np.mean(reid_lat)) if n else 0.0,
        total_ms_mean=mean_tot,
        total_ms_p95=float(np.percentile(total_lat, 95)) if n else 0.0,
        effective_fps=(1000.0 / mean_tot) if mean_tot > 0 else 0.0,
    )

    e2e_metrics: Optional[ThresholdMetrics] = None
    if e2e_gt:
        correct = sum(1 for g, p in zip(e2e_gt, e2e_pred) if g == p)
        n_gen = sum(1 for ig in e2e_is_gen if ig)
        n_imp = len(e2e_is_gen) - n_gen
        fr = sum(1 for g, p, ig in zip(e2e_gt, e2e_pred, e2e_is_gen) if ig and p == "Unknown")
        wrong_id = sum(1 for g, p, ig in zip(e2e_gt, e2e_pred, e2e_is_gen) if ig and p != "Unknown" and p != g)
        fa = sum(1 for g, p, ig in zip(e2e_gt, e2e_pred, e2e_is_gen) if (not ig) and p != "Unknown")
        classes = sorted(set(e2e_gt))
        precs, recs, f1s = [], [], []
        for c in classes:
            c_tp = sum(1 for g, p in zip(e2e_gt, e2e_pred) if g == c and p == c)
            c_fp = sum(1 for g, p in zip(e2e_gt, e2e_pred) if g != c and p == c)
            c_fn = sum(1 for g, p in zip(e2e_gt, e2e_pred) if g == c and p != c)
            pv = c_tp / (c_tp + c_fp) if (c_tp + c_fp) > 0 else 0.0
            rv = c_tp / (c_tp + c_fn) if (c_tp + c_fn) > 0 else 0.0
            fv = (2 * pv * rv / (pv + rv)) if (pv + rv) > 0 else 0.0
            precs.append(pv)
            recs.append(rv)
            f1s.append(fv)
        e2e_metrics = ThresholdMetrics(
            threshold=cfg.matcher.face_threshold,
            margin_delta=cfg.matcher.margin_delta,
            accuracy=correct / float(len(e2e_gt)),
            precision=float(np.mean(precs)),
            recall=float(np.mean(recs)),
            f1=float(np.mean(f1s)),
            far=(fa / float(n_imp)) if n_imp > 0 else (wrong_id / float(max(n_gen, 1))),
            frr=(fr / float(n_gen)) if n_gen > 0 else 0.0,
            wrong_id_rate=(wrong_id / float(n_gen)) if n_gen > 0 else 0.0,
            total_probes=len(e2e_gt),
            genuine_probes=n_gen,
            impostor_probes=n_imp,
        )

    return probes, lat_summary, e2e_metrics


def _print_report(
    sweep: List[ThresholdMetrics],
    latency: LatencySummary,
    active_threshold: float,
    e2e_metrics: Optional[ThresholdMetrics] = None,
    skipped_stats: Optional[Dict[str, int]] = None,
) -> None:
    print("\n" + "=" * 86)
    print("PoseID Evaluation & Calibration Report")
    print("=" * 86)

    print("\n[Per-Stage Latency Breakdown]")
    print(f"  Evaluated Frames/Probes : {latency.frames_evaluated}")
    print(f"  Capture                 : {latency.capture_ms_mean:6.2f} ms")
    print(f"  YOLO-Pose + BoT-SORT    : {latency.pose_ms_mean:6.2f} ms")
    print(f"  Quality Gate            : {latency.gate_ms_mean:6.2f} ms")
    print(f"  ArcFace (InsightFace)   : {latency.face_ms_mean:6.2f} ms")
    print(f"  Body Re-ID (OSNet)      : {latency.reid_ms_mean:6.2f} ms")
    print(f"  Total Latency (mean/p95): {latency.total_ms_mean:6.2f} ms / {latency.total_ms_p95:6.2f} ms")
    print(f"  Effective Throughput    : {latency.effective_fps:6.2f} FPS")

    if skipped_stats:
        print(f"\n[Quality-Gate Skipped Probes]: {skipped_stats}")

    if e2e_metrics is not None:
        print("\n[End-to-End Temporal Pipeline (BoT-SORT + Voting + Re-ID)]")
        print(
            f"  Acc={e2e_metrics.accuracy*100:.2f}% | Prec={e2e_metrics.precision*100:.2f}% | "
            f"Rec={e2e_metrics.recall*100:.2f}% | F1={e2e_metrics.f1*100:.2f}% | "
            f"FAR={e2e_metrics.far*100:.2f}% | FRR={e2e_metrics.frr*100:.2f}%"
        )

    if not sweep:
        print("\nNo labeled probes evaluated for threshold sweep.")
        return

    print(f"\n[Threshold Sweep (0.35 -> 0.75) | margin_delta={sweep[0].margin_delta:.2f} | Probes={sweep[0].total_probes}]")
    if sweep[0].impostor_probes == 0:
        print("  Note: 0 unknown/impostor probes in test set; FAR reflects wrong-ID accepts across enrolled classes.")
    header = (
        f"{'Thresh':>7} | {'Acc':>7} | {'Prec':>7} | {'Recall':>7} | {'F1':>7} | "
        f"{'FAR':>7} | {'FRR':>7} | {'WrongID':>7}"
    )
    print(header)
    print("-" * len(header))

    zero_far_candidates = [m for m in sweep if m.far == 0.0]
    best_zero_far = min(zero_far_candidates, key=lambda m: (m.frr, m.threshold)) if zero_far_candidates else None
    best_f1 = max(sweep, key=lambda m: (m.f1, -m.far))

    for m in sweep:
        tags: List[str] = []
        if abs(m.threshold - active_threshold) < 1e-4:
            tags.append("ACTIVE")
        if best_zero_far is not None and abs(m.threshold - best_zero_far.threshold) < 1e-4:
            tags.append("0%-FAR-REC")
        if abs(m.threshold - best_f1.threshold) < 1e-4:
            tags.append("BEST-F1")
        suffix = f"  <-- {', '.join(tags)}" if tags else ""
        print(
            f"{m.threshold:7.3f} | {m.accuracy*100:6.2f}% | {m.precision*100:6.2f}% | "
            f"{m.recall*100:6.2f}% | {m.f1*100:6.2f}% | {m.far*100:6.2f}% | "
            f"{m.frr*100:6.2f}% | {m.wrong_id_rate*100:6.2f}%{suffix}"
        )

    if best_zero_far is not None:
        print(
            f"\nRecommended 0% FAR Threshold: {best_zero_far.threshold:.3f} "
            f"(FRR={best_zero_far.frr*100:.2f}%, F1={best_zero_far.f1*100:.2f}%)"
        )
    else:
        min_far = min(sweep, key=lambda m: (m.far, m.frr))
        print(
            f"\nMinimum Observed FAR Threshold: {min_far.threshold:.3f} "
            f"(FAR={min_far.far*100:.2f}%, FRR={min_far.frr*100:.2f}%)"
        )
    print("=" * 86)


def main() -> None:
    parser = argparse.ArgumentParser(description="PoseID Evaluation & FAR/FRR Calibration Suite")
    parser.add_argument("--config", type=str, default=None, help="Path to config.yaml")
    parser.add_argument("--test-dir", type=str, default=None, help="Labeled folder: <test_dir>/<person_name>/*.jpg")
    parser.add_argument("--video", type=str, default=None, help="Video file path for latency & annotated evaluation")
    parser.add_argument("--annotations", type=str, default=None, help="JSON annotations file for --video")
    parser.add_argument("--margin-delta", type=float, default=None, help="Override margin_delta during sweep")
    parser.add_argument("--step", type=float, default=0.025, help="Threshold sweep step size across [0.35, 0.75]")
    parser.add_argument("--no-pose", action="store_true", help="Skip YOLO-Pose on tight portrait test folders")
    parser.add_argument("--output-json", type=str, default=None, help="Optional JSON path to save full benchmark report")
    args = parser.parse_args()

    if not args.test_dir and not args.video:
        parser.error("Provide either --test-dir or --video.")

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    cfg = load_config(args.config)
    margin_delta = cfg.matcher.margin_delta if args.margin_delta is None else float(args.margin_delta)
    thresholds = list(np.round(np.arange(0.35, 0.7501, args.step), 4))

    e2e_metrics: Optional[ThresholdMetrics] = None
    skipped_stats: Optional[Dict[str, int]] = None

    if args.test_dir:
        registry = EmbeddingRegistry(cfg.registry, base_dir=cfg.base_dir)
        if not registry.list_persons():
            logger.warning("Registry is empty! Enroll people first using enroll.py.")
        quality_gate = QualityGate(cfg.quality_gate)
        identity_engine = IdentityEngine(cfg, load_reid=False)
        perception = None if args.no_pose else PosePerception(cfg)

        probes, latency, skipped_stats = _evaluate_folder(
            test_dir=Path(args.test_dir),
            registry=registry,
            perception=perception,
            quality_gate=quality_gate,
            identity_engine=identity_engine,
        )
    else:
        pipeline = PoseIDPipeline(cfg)
        probes, latency, e2e_metrics = _evaluate_video(
            video_path=Path(args.video),
            annotations_path=Path(args.annotations) if args.annotations else None,
            pipeline=pipeline,
        )

    sweep = evaluate_threshold_sweep(probes, thresholds=thresholds, margin_delta=margin_delta)
    _print_report(
        sweep=sweep,
        latency=latency,
        active_threshold=cfg.matcher.face_threshold,
        e2e_metrics=e2e_metrics,
        skipped_stats=skipped_stats,
    )

    if args.output_json:
        payload = {
            "latency": asdict(latency),
            "e2e_metrics": asdict(e2e_metrics) if e2e_metrics else None,
            "skipped_stats": skipped_stats,
            "sweep": [asdict(m) for m in sweep],
        }
        out_p = Path(args.output_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        with out_p.open("w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2)
        print(f"Saved evaluation report to {out_p}")


if __name__ == "__main__":
    main()
