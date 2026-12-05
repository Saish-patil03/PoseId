"""Stage 3 — Multi-Modal Identity Engine (InsightFace ArcFace + OSNet Body Re-ID)."""

from __future__ import annotations

import argparse
import inspect
import logging
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from src.config import PoseIDConfig, detect_torch_device, load_config, select_onnx_providers
from src.quality_gate import QualityGate, QualityResult

logger = logging.getLogger(__name__)

# Official HuggingFace weights from KaiyangZhou/osnet
OSNET_MSMT17_URL = (
    "https://huggingface.co/kaiyangzhou/osnet/resolve/main/"
    "osnet_x1_0_msmt17_combineall_256x128_amsgrad_ep150_stp60_lr0.0015_b64_fb10_softmax_labelsmooth_flip_jitter.pth"
)
OSNET_IMAGENET_URL = "https://huggingface.co/kaiyangzhou/osnet/resolve/main/osnet_x1_0_imagenet.pth"


@dataclass
class FaceExtractionResult:
    """Result of 5-point aligned ArcFace embedding extraction."""

    embedding: np.ndarray                 # L2-normalized 512-D float32
    face_bbox: Tuple[int, int, int, int]  # [x1, y1, x2, y2] in full-frame coords
    kps5: np.ndarray                      # (5, 2) float32 facial landmarks in full-frame coords
    det_score: float
    face_ms: float
    quality: Optional[QualityResult] = None


@dataclass
class BodyReIDResult:
    """Result of OSNet / ResNet50-ReID body appearance embedding extraction."""

    embedding: np.ndarray                 # L2-normalized 512-D float32
    reid_ms: float
    backbone: str


def l2_normalize(vec: np.ndarray) -> np.ndarray:
    """Return L2-normalized float32 vector."""
    arr = np.asarray(vec, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(arr))
    if norm < 1e-12:
        return arr
    return (arr / norm).astype(np.float32)


def _create_ort_session(onnx_path: Path, providers: List[str]):
    """Create ONNX Runtime session with graceful provider fallback to CPU."""
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    try:
        sess = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=providers)
        active = sess.get_providers()[0] if sess.get_providers() else "CPUExecutionProvider"
        return sess, active
    except Exception as exc:
        if providers != ["CPUExecutionProvider"]:
            logger.warning("ONNX session failed with %s (%s); falling back to CPUExecutionProvider.", providers, exc)
            sess = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])
            return sess, "CPUExecutionProvider"
        raise


def _build_osnet_pytorch_model():
    """Construct pure-PyTorch OSNet-x1.0 matching deep-person-reid checkpoint keys."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class ConvLayer(nn.Module):
        def __init__(self, in_c: int, out_c: int, k: int, stride: int = 1, padding: int = 0) -> None:
            super().__init__()
            self.conv = nn.Conv2d(in_c, out_c, k, stride=stride, padding=padding, bias=False)
            self.bn = nn.BatchNorm2d(out_c)
            self.relu = nn.ReLU(inplace=True)

        def forward(self, x):
            return self.relu(self.bn(self.conv(x)))

    class Conv1x1(nn.Module):
        def __init__(self, in_c: int, out_c: int, stride: int = 1) -> None:
            super().__init__()
            self.conv = nn.Conv2d(in_c, out_c, 1, stride=stride, padding=0, bias=False)
            self.bn = nn.BatchNorm2d(out_c)
            self.relu = nn.ReLU(inplace=True)

        def forward(self, x):
            return self.relu(self.bn(self.conv(x)))

    class Conv1x1Linear(nn.Module):
        def __init__(self, in_c: int, out_c: int, stride: int = 1, bn: bool = True) -> None:
            super().__init__()
            self.conv = nn.Conv2d(in_c, out_c, 1, stride=stride, padding=0, bias=False)
            self.bn = nn.BatchNorm2d(out_c) if bn else None

        def forward(self, x):
            x = self.conv(x)
            if self.bn is not None:
                x = self.bn(x)
            return x

    class LightConv3x3(nn.Module):
        def __init__(self, in_c: int, out_c: int) -> None:
            super().__init__()
            self.conv1 = nn.Conv2d(in_c, out_c, 1, stride=1, padding=0, bias=False)
            self.conv2 = nn.Conv2d(out_c, out_c, 3, stride=1, padding=1, bias=False, groups=out_c)
            self.bn = nn.BatchNorm2d(out_c)
            self.relu = nn.ReLU(inplace=True)

        def forward(self, x):
            return self.relu(self.bn(self.conv2(self.conv1(x))))

    class ChannelGate(nn.Module):
        def __init__(self, in_c: int, num_reduction: int = 16) -> None:
            super().__init__()
            self.global_avgpool = nn.AdaptiveAvgPool2d(1)
            self.fc1 = nn.Conv2d(in_c, in_c // num_reduction, 1, bias=True)
            self.relu = nn.ReLU(inplace=True)
            self.fc2 = nn.Conv2d(in_c // num_reduction, in_c, 1, bias=True)
            self.gate_activation = nn.Sigmoid()

        def forward(self, x):
            out = self.global_avgpool(x)
            out = self.fc1(out)
            out = self.relu(out)
            out = self.fc2(out)
            return x * self.gate_activation(out)

    class OSBlock(nn.Module):
        def __init__(self, in_c: int, out_c: int, bottleneck_reduction: int = 4) -> None:
            super().__init__()
            mid_c = out_c // bottleneck_reduction
            self.conv1 = Conv1x1(in_c, mid_c)
            self.conv2a = LightConv3x3(mid_c, mid_c)
            self.conv2b = nn.Sequential(LightConv3x3(mid_c, mid_c), LightConv3x3(mid_c, mid_c))
            self.conv2c = nn.Sequential(
                LightConv3x3(mid_c, mid_c), LightConv3x3(mid_c, mid_c), LightConv3x3(mid_c, mid_c)
            )
            self.conv2d = nn.Sequential(
                LightConv3x3(mid_c, mid_c),
                LightConv3x3(mid_c, mid_c),
                LightConv3x3(mid_c, mid_c),
                LightConv3x3(mid_c, mid_c),
            )
            self.gate = ChannelGate(mid_c)
            self.conv3 = Conv1x1Linear(mid_c, out_c)
            self.downsample = Conv1x1Linear(in_c, out_c) if in_c != out_c else None

        def forward(self, x):
            identity = x if self.downsample is None else self.downsample(x)
            x1 = self.conv1(x)
            x2a = self.conv2a(x1)
            x2b = self.conv2b(x1)
            x2c = self.conv2c(x1)
            x2d = self.conv2d(x1)
            x2 = self.gate(x2a) + self.gate(x2b) + self.gate(x2c) + self.gate(x2d)
            x3 = self.conv3(x2)
            return F.relu(identity + x3, inplace=True)

    class OSNet(nn.Module):
        def __init__(self, feature_dim: int = 512) -> None:
            super().__init__()
            channels = [64, 256, 384, 512]
            layers = [2, 2, 2]
            self.conv1 = ConvLayer(3, channels[0], 7, stride=2, padding=3)
            self.maxpool = nn.MaxPool2d(3, stride=2, padding=1)
            self.conv2 = self._make_layer(channels[0], channels[1], layers[0], reduce_spatial=True)
            self.conv3 = self._make_layer(channels[1], channels[2], layers[1], reduce_spatial=True)
            self.conv4 = self._make_layer(channels[2], channels[3], layers[2], reduce_spatial=False)
            self.conv5 = Conv1x1(channels[3], channels[3])
            self.global_avgpool = nn.AdaptiveAvgPool2d(1)
            self.fc = nn.Sequential(
                nn.Linear(channels[3], feature_dim),
                nn.BatchNorm1d(feature_dim),
                nn.ReLU(inplace=True),
            )

        @staticmethod
        def _make_layer(in_c: int, out_c: int, num_layers: int, reduce_spatial: bool) -> nn.Sequential:
            blocks: List[nn.Module] = [OSBlock(in_c, out_c)]
            for _ in range(1, num_layers):
                blocks.append(OSBlock(out_c, out_c))
            if reduce_spatial:
                blocks.append(nn.Sequential(Conv1x1(out_c, out_c), nn.AvgPool2d(2, stride=2)))
            return nn.Sequential(*blocks)

        def forward(self, x):
            x = self.maxpool(self.conv1(x))
            x = self.conv2(x)
            x = self.conv3(x)
            x = self.conv4(x)
            x = self.conv5(x)
            v = self.global_avgpool(x).view(x.size(0), -1)
            return self.fc(v)

    return OSNet(feature_dim=512)


def _load_clean_state_dict(ckpt_path: Path) -> Dict[str, object]:
    import torch

    ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    if isinstance(ckpt, dict) and "state_dict" in ckpt:
        ckpt = ckpt["state_dict"]
    cleaned: Dict[str, object] = {}
    for k, v in ckpt.items():
        name = k[7:] if k.startswith("module.") else k
        if name.startswith("classifier."):
            continue
        cleaned[name] = v
    return cleaned


def _export_pytorch_to_onnx(model, dummy_input, onnx_output_path: Path) -> None:
    """Export a PyTorch module to ONNX using legacy TorchScript exporter on PyTorch >=2.6."""
    import torch

    export_kwargs: Dict[str, Any] = {
        "export_params": True,
        "opset_version": 12,
        "do_constant_folding": True,
        "input_names": ["input"],
        "output_names": ["embedding"],
        "dynamic_axes": {"input": {0: "batch_size"}, "embedding": {0: "batch_size"}},
    }
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        export_kwargs["dynamo"] = False
    torch.onnx.export(model, dummy_input, str(onnx_output_path), **export_kwargs)


def export_osnet_to_onnx(
    onnx_output_path: Path,
    weights_dir: Path,
    auto_download: bool = True,
    input_size: Tuple[int, int] = (256, 128),
) -> bool:
    """Ensure OSNet-x1.0 ONNX exists by downloading weights and exporting via PyTorch."""
    if onnx_output_path.exists():
        return True

    weights_dir.mkdir(parents=True, exist_ok=True)
    onnx_output_path.parent.mkdir(parents=True, exist_ok=True)

    candidates = [
        ("osnet_x1_0_msmt17.pth", OSNET_MSMT17_URL),
        ("osnet_x1_0_imagenet.pth", OSNET_IMAGENET_URL),
    ]

    selected_pth: Optional[Path] = None
    for fname, _ in candidates:
        p = weights_dir / fname
        if p.exists() and p.stat().st_size > 1_000_000:
            selected_pth = p
            break

    if selected_pth is None and auto_download:
        for fname, url in candidates:
            target = weights_dir / fname
            try:
                logger.info("Downloading OSNet-x1.0 weights from %s -> %s", url, target)
                urllib.request.urlretrieve(url, str(target))
                if target.exists() and target.stat().st_size > 1_000_000:
                    selected_pth = target
                    break
            except Exception as exc:
                logger.warning("Failed downloading %s: %s", fname, exc)
                if target.exists():
                    target.unlink()

    if selected_pth is None:
        return False

    try:
        import torch

        model = _build_osnet_pytorch_model()
        state_dict = _load_clean_state_dict(selected_pth)
        missing, unexpected = model.load_state_dict(state_dict, strict=False)
        if missing:
            logger.debug("OSNet missing keys during load: %s", missing)
        if unexpected:
            logger.debug("OSNet unexpected keys during load: %s", unexpected)
        model.eval()

        h, w = input_size
        dummy = torch.randn(1, 3, h, w, dtype=torch.float32)
        _export_pytorch_to_onnx(model, dummy, onnx_output_path)
        logger.info("Exported OSNet-x1.0 ONNX model to %s", onnx_output_path)
        return onnx_output_path.exists()
    except Exception as exc:
        logger.warning("OSNet ONNX export failed: %s", exc)
        return False


def export_resnet50_reid_fallback(
    onnx_output_path: Path,
    input_size: Tuple[int, int] = (256, 128),
) -> bool:
    """Build and export a lightweight ResNet50-ReID (2048 -> 512) fallback ONNX model."""
    if onnx_output_path.exists():
        return True

    onnx_output_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        import torch
        import torch.nn as nn
        import torchvision.models as tv_models

        class ResNet50ReID(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                try:
                    backbone = tv_models.resnet50(weights=tv_models.ResNet50_Weights.DEFAULT)
                except Exception as exc:
                    logger.warning("Could not load pretrained ResNet50 weights (%s); using uninitialized fallback.", exc)
                    backbone = tv_models.resnet50(weights=None)
                self.features = nn.Sequential(*list(backbone.children())[:-1])
                self.proj = nn.Linear(2048, 512, bias=False)
                nn.init.orthogonal_(self.proj.weight)

            def forward(self, x):
                feat = self.features(x).flatten(1)
                return self.proj(feat)

        torch.manual_seed(42)
        model = ResNet50ReID().eval()
        h, w = input_size
        dummy = torch.randn(1, 3, h, w, dtype=torch.float32)
        _export_pytorch_to_onnx(model, dummy, onnx_output_path)
        logger.info("Exported ResNet50-ReID fallback ONNX model to %s", onnx_output_path)
        return onnx_output_path.exists()
    except Exception as exc:
        logger.error("Failed to build ResNet50-ReID fallback ONNX: %s", exc)
        return False


class IdentityEngine:
    """Stage 3 Multi-Modal Feature Extractor: InsightFace ArcFace + OSNet Body Re-ID."""

    IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 1, 3)
    IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 1, 3)

    def __init__(self, cfg: PoseIDConfig, load_reid: bool = True) -> None:
        self.cfg = cfg
        self.torch_device = detect_torch_device(cfg.device.preferred)
        self.onnx_providers = select_onnx_providers(cfg.device.onnx_providers, self.torch_device)
        self.face_app = self._init_insightface()
        self.rec_model = self._find_recognition_model()

        self.reid_session: Optional[Any] = None
        self.reid_input_name: Optional[str] = None
        self.reid_backbone_name: str = "disabled"
        self.reid_provider: str = "CPUExecutionProvider"
        if load_reid:
            self._init_reid()

    def _init_insightface(self):
        from insightface.app import FaceAnalysis

        ctx_id = 0 if self.torch_device in ("cuda", "mps") else -1
        det_size = tuple(self.cfg.identity.face_det_size)
        det_thresh = self.cfg.identity.face_det_thresh

        try:
            app = FaceAnalysis(
                name=self.cfg.identity.face_model_name,
                allowed_modules=["detection", "recognition"],
                providers=self.onnx_providers,
            )
            app.prepare(ctx_id=ctx_id, det_size=det_size, det_thresh=det_thresh)
            logger.info(
                "Loaded InsightFace pack '%s' (detection+recognition) with providers=%s, det_size=%s",
                self.cfg.identity.face_model_name,
                self.onnx_providers,
                det_size,
            )
            return app
        except Exception as exc:
            if self.onnx_providers != ["CPUExecutionProvider"]:
                logger.warning(
                    "InsightFace init failed with providers=%s (%s); falling back to CPUExecutionProvider.",
                    self.onnx_providers,
                    exc,
                )
                app = FaceAnalysis(
                    name=self.cfg.identity.face_model_name,
                    allowed_modules=["detection", "recognition"],
                    providers=["CPUExecutionProvider"],
                )
                app.prepare(ctx_id=-1, det_size=det_size, det_thresh=det_thresh)
                return app
            raise

    def _find_recognition_model(self):
        models_dict = getattr(self.face_app, "models", {})
        if isinstance(models_dict, dict):
            return models_dict.get("recognition")
        return None

    def _init_reid(self) -> None:
        osnet_path = self.cfg.resolve_path(self.cfg.identity.reid_model_path)
        weights_dir = self.cfg.resolve_path(self.cfg.identity.reid_weights_dir)
        fallback_path = self.cfg.resolve_path(self.cfg.identity.reid_fallback_path)
        input_size = tuple(self.cfg.identity.reid_input_size)

        if not osnet_path.exists():
            export_osnet_to_onnx(
                onnx_output_path=osnet_path,
                weights_dir=weights_dir,
                auto_download=self.cfg.identity.reid_auto_download,
                input_size=input_size,
            )

        target_path: Optional[Path] = None
        if osnet_path.exists():
            target_path = osnet_path
            self.reid_backbone_name = self.cfg.identity.reid_model_name
        else:
            logger.warning("OSNet ONNX unavailable at %s; preparing ResNet50-ReID fallback.", osnet_path)
            if export_resnet50_reid_fallback(fallback_path, input_size=input_size):
                target_path = fallback_path
                self.reid_backbone_name = "resnet50_reid"

        if target_path is None:
            logger.warning("No Body Re-ID ONNX model available; running face-only mode.")
            return

        sess, active_provider = _create_ort_session(target_path, self.onnx_providers)
        self.reid_session = sess
        self.reid_input_name = sess.get_inputs()[0].name
        self.reid_provider = active_provider
        logger.info("Loaded Body Re-ID '%s' (%s) on %s", self.reid_backbone_name, target_path.name, active_provider)

    def extract_aligned_face_embedding(self, frame: np.ndarray, kps5: np.ndarray) -> Optional[np.ndarray]:
        """Directly run 5-point affine norm_crop + ArcFace recognition on known landmarks."""
        if self.rec_model is None or kps5 is None or len(kps5) < 5:
            return None
        from insightface.utils import face_align

        aligned = face_align.norm_crop(frame, np.asarray(kps5, dtype=np.float32), image_size=112)
        feat = self.rec_model.get_feat(aligned)
        return l2_normalize(feat)

    def extract_face_embedding(
        self,
        frame: np.ndarray,
        head_crop_roi: Optional[Tuple[int, int, int, int]] = None,
        quality_gate: Optional[QualityGate] = None,
        expected_anchors: Optional[Sequence[Tuple[float, float]]] = None,
        quality_sink: Optional[List[QualityResult]] = None,
    ) -> Optional[FaceExtractionResult]:
        """Detect face, verify landmark ownership, align 5-pt crop, and extract 512-D ArcFace vector."""
        t0 = time.perf_counter()
        if frame is None or frame.size == 0:
            return None

        img_h, img_w = frame.shape[:2]
        if head_crop_roi is not None:
            x1, y1, x2, y2 = head_crop_roi
            x1 = max(0, int(x1))
            y1 = max(0, int(y1))
            x2 = min(img_w, int(x2))
            y2 = min(img_h, int(y2))
            if x2 - x1 < 24 or y2 - y1 < 24:
                return None
            search_img = frame[y1:y2, x1:x2]
            offset_x, offset_y = x1, y1
        else:
            search_img = frame
            offset_x, offset_y = 0, 0

        faces = self.face_app.get(search_img)
        if not faces:
            return None

        if expected_anchors:
            anchors_arr = np.asarray(expected_anchors, dtype=np.float32).reshape(-1, 2)
            anchor_cx = float(np.mean(anchors_arr[:, 0]))
            anchor_cy = float(np.mean(anchors_arr[:, 1]))
            required_inside = max(1, len(anchors_arr) - 1)

            owned: List[Tuple[float, Any]] = []
            for f in faces:
                fb = f.bbox.astype(np.float32)
                fx1 = float(fb[0] + offset_x)
                fy1 = float(fb[1] + offset_y)
                fx2 = float(fb[2] + offset_x)
                fy2 = float(fb[3] + offset_y)
                fw = max(fx2 - fx1, 1.0)
                fh = max(fy2 - fy1, 1.0)
                mx = 0.18 * fw
                my = 0.18 * fh
                inside = int(
                    sum(
                        1
                        for ax, ay in anchors_arr
                        if (fx1 - mx <= ax <= fx2 + mx) and (fy1 - my <= ay <= fy2 + my)
                    )
                )
                fcx = 0.5 * (fx1 + fx2)
                fcy = 0.5 * (fy1 + fy2)
                dist_norm = float(np.hypot(fcx - anchor_cx, fcy - anchor_cy)) / max(fw, fh)
                if inside >= required_inside and dist_norm <= 0.45:
                    det_s = float(getattr(f, "det_score", 0.5))
                    owned.append((0.35 * det_s - 1.2 * dist_norm, f))

            if not owned:
                return None
            best_face = max(owned, key=lambda item: item[0])[1]
        else:
            # Choose the face closest to crop center weighted by detection confidence
            crop_cx = search_img.shape[1] * 0.5
            crop_cy = search_img.shape[0] * 0.5
            crop_diag = max(float(np.hypot(search_img.shape[1], search_img.shape[0])), 1.0)

            def _score_face(f) -> float:
                bx1, by1, bx2, by2 = f.bbox[:4]
                fcx = 0.5 * (bx1 + bx2)
                fcy = 0.5 * (by1 + by2)
                dist_norm = float(np.hypot(fcx - crop_cx, fcy - crop_cy)) / crop_diag
                area_bonus = min(1.0, ((bx2 - bx1) * (by2 - by1)) / max(search_img.shape[0] * search_img.shape[1], 1))
                det_s = float(getattr(f, "det_score", 0.5))
                return det_s + 0.35 * area_bonus - 0.8 * dist_norm

            best_face = max(faces, key=_score_face)
        fb = best_face.bbox.astype(np.float32)
        fx1 = int(round(fb[0] + offset_x))
        fy1 = int(round(fb[1] + offset_y))
        fx2 = int(round(fb[2] + offset_x))
        fy2 = int(round(fb[3] + offset_y))
        face_bbox = (
            max(0, fx1),
            max(0, fy1),
            min(img_w, fx2),
            min(img_h, fy2),
        )

        raw_kps = getattr(best_face, "kps", None)
        if raw_kps is not None:
            kps5 = raw_kps.astype(np.float32).copy()
            kps5[:, 0] += float(offset_x)
            kps5[:, 1] += float(offset_y)
        else:
            kps5 = np.zeros((5, 2), dtype=np.float32)

        q_res: Optional[QualityResult] = None
        if quality_gate is not None:
            q_res = quality_gate.evaluate_detected_face(frame, face_bbox, kps5=kps5 if raw_kps is not None else None)
            if quality_sink is not None:
                quality_sink.append(q_res)
            if not q_res.passed:
                return None
        else:
            fw = face_bbox[2] - face_bbox[0]
            fh = face_bbox[3] - face_bbox[1]
            if fw < self.cfg.quality_gate.min_face_width or fh < self.cfg.quality_gate.min_face_height:
                return None

        emb = getattr(best_face, "normed_embedding", None)
        if emb is None:
            emb = getattr(best_face, "embedding", None)
        if emb is None and raw_kps is not None:
            emb = self.extract_aligned_face_embedding(frame, kps5)
        if emb is None:
            return None

        face_ms = (time.perf_counter() - t0) * 1000.0
        return FaceExtractionResult(
            embedding=l2_normalize(emb),
            face_bbox=face_bbox,
            kps5=kps5,
            det_score=float(getattr(best_face, "det_score", 0.0)),
            face_ms=face_ms,
            quality=q_res,
        )

    def extract_body_reid(
        self,
        frame: np.ndarray,
        person_bbox: np.ndarray,
    ) -> Optional[BodyReIDResult]:
        """Extract L2-normalized 512-D body appearance embedding from person crop."""
        if self.reid_session is None or self.reid_input_name is None:
            return None
        t0 = time.perf_counter()

        img_h, img_w = frame.shape[:2]
        x1 = max(0, int(round(float(person_bbox[0]))))
        y1 = max(0, int(round(float(person_bbox[1]))))
        x2 = min(img_w, int(round(float(person_bbox[2]))))
        y2 = min(img_h, int(round(float(person_bbox[3]))))

        cw = x2 - x1
        ch = y2 - y1
        if cw < self.cfg.identity.reid_min_crop_width or ch < self.cfg.identity.reid_min_crop_height:
            return None

        crop = frame[y1:y2, x1:x2]
        target_h, target_w = self.cfg.identity.reid_input_size
        resized = cv2.resize(crop, (target_w, target_h), interpolation=cv2.INTER_LINEAR)
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        normed = (rgb - self.IMAGENET_MEAN) / self.IMAGENET_STD
        tensor = np.transpose(normed, (2, 0, 1))[np.newaxis, ...].astype(np.float32)

        outputs = self.reid_session.run(None, {self.reid_input_name: tensor})
        emb = l2_normalize(outputs[0][0])
        reid_ms = (time.perf_counter() - t0) * 1000.0
        return BodyReIDResult(embedding=emb, reid_ms=reid_ms, backbone=self.reid_backbone_name)


def _main_cli() -> None:
    parser = argparse.ArgumentParser(description="PoseID Identity Engine model setup helper")
    parser.add_argument("--config", type=str, default=None, help="Path to config.yaml")
    parser.add_argument("--download", action="store_true", help="Pre-download and export InsightFace + OSNet models")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    cfg = load_config(args.config)
    if args.download:
        engine = IdentityEngine(cfg, load_reid=True)
        logger.info(
            "Models ready | face=%s | reid=%s (%s)",
            cfg.identity.face_model_name,
            engine.reid_backbone_name,
            engine.reid_provider,
        )


if __name__ == "__main__":
    _main_cli()
