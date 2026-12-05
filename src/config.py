"""Configuration loader and hardware acceleration discovery for PoseID."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import yaml
from pydantic import BaseModel, Field, field_validator


PROJECT_ROOT = Path(__file__).resolve().parent.parent


class SourceConfig(BaseModel):
    input: Union[int, str] = 0
    width: int = Field(default=1280, ge=160)
    height: int = Field(default=720, ge=120)
    fps: int = Field(default=30, ge=1)
    reconnect_delay_sec: float = Field(default=2.0, ge=0.1)
    max_queue_size: int = Field(default=1, ge=1)
    drop_stale: Optional[bool] = None


class DeviceConfig(BaseModel):
    preferred: str = "auto"
    onnx_providers: List[str] = Field(default_factory=lambda: ["auto"])

    @field_validator("preferred")
    @classmethod
    def _validate_preferred(cls, value: str) -> str:
        allowed = {"auto", "cuda", "mps", "cpu"}
        normalized = value.strip().lower()
        if normalized not in allowed:
            raise ValueError(f"device.preferred must be one of {sorted(allowed)}, got {value!r}")
        return normalized


class PerceptionConfig(BaseModel):
    pose_model: str = "yolo11s-pose.pt"
    tracker_config: str = "botsort.yaml"
    conf_threshold: float = Field(default=0.40, ge=0.05, le=0.99)
    iou_threshold: float = Field(default=0.50, ge=0.05, le=0.99)
    imgsz: int = Field(default=640, ge=160)
    classes: List[int] = Field(default_factory=lambda: [0])


class QualityGateConfig(BaseModel):
    min_face_width: int = Field(default=64, ge=16)
    min_face_height: int = Field(default=64, ge=16)
    min_laplacian_var: float = Field(default=85.0, ge=0.0)
    min_frontality_score: float = Field(default=0.45, ge=0.0, le=1.0)
    max_yaw_degrees: float = Field(default=35.0, ge=5.0, le=90.0)
    min_keypoint_conf: float = Field(default=0.35, ge=0.0, le=1.0)
    face_crop_expand: float = Field(default=0.25, ge=0.0, le=1.5)
    head_search_expand: float = Field(default=1.85, ge=1.0, le=3.5)


class IdentityConfig(BaseModel):
    face_model_name: str = "buffalo_l"
    face_det_size: Tuple[int, int] = (640, 640)
    face_det_thresh: float = Field(default=0.50, ge=0.05, le=0.99)
    reverify_interval: int = Field(default=20, ge=1)
    reid_model_name: str = "osnet_x1_0"
    reid_model_path: str = "models/osnet_x1_0.onnx"
    reid_fallback_path: str = "models/resnet50_reid.onnx"
    reid_weights_dir: str = "models/weights"
    reid_input_size: Tuple[int, int] = (256, 128)
    reid_auto_download: bool = True
    reid_min_crop_width: int = Field(default=48, ge=16)
    reid_min_crop_height: int = Field(default=96, ge=32)


class MatcherConfig(BaseModel):
    face_threshold: float = Field(default=0.55, ge=0.0, le=1.0)
    margin_delta: float = Field(default=0.08, ge=0.0, le=1.0)
    reid_threshold: float = Field(default=0.76, ge=0.0, le=1.0)
    reid_margin_delta: float = Field(default=0.08, ge=0.0, le=1.0)
    voting_window: int = Field(default=5, ge=1)
    min_votes_to_lock: int = Field(default=3, ge=1)
    overwrite_min_votes: int = Field(default=4, ge=1)
    overwrite_min_similarity: float = Field(default=0.68, ge=0.0, le=1.0)
    session_reid_ttl_sec: float = Field(default=300.0, ge=1.0)
    session_reid_ema_alpha: float = Field(default=0.25, ge=0.01, le=1.0)
    track_stale_frames: int = Field(default=60, ge=5)


class RegistryConfig(BaseModel):
    db_path: str = "data/registry/poseid.db"
    index_path: str = "data/registry/embeddings.faiss"
    use_faiss: bool = True
    conflict_threshold: float = Field(default=0.65, ge=0.0, le=1.0)
    embedding_dim: int = Field(default=512, ge=64)


class EnrollmentConfig(BaseModel):
    target_samples: int = Field(default=12, ge=1, le=50)
    min_samples: int = Field(default=5, ge=1)
    min_pose_diversity_cosine_max: float = Field(default=0.985, ge=0.5, le=1.0)
    sample_interval_sec: float = Field(default=0.35, ge=0.0)
    video_frame_stride: int = Field(default=10, ge=1)


class VisualizationConfig(BaseModel):
    show_skeleton: bool = True
    show_debug: bool = True
    window_name: str = "PoseID — Multi-Modal Person Identity"
    max_display_width: int = Field(default=1440, ge=320)


class WebConfig(BaseModel):
    host: str = "0.0.0.0"
    port: int = Field(default=8000, ge=1, le=65535)
    jpeg_quality: int = Field(default=82, ge=10, le=100)
    max_event_log: int = Field(default=200, ge=10)
    target_fps: float = Field(default=15.0, ge=0.0, le=120.0)


class PoseIDConfig(BaseModel):
    source: SourceConfig = Field(default_factory=SourceConfig)
    device: DeviceConfig = Field(default_factory=DeviceConfig)
    perception: PerceptionConfig = Field(default_factory=PerceptionConfig)
    quality_gate: QualityGateConfig = Field(default_factory=QualityGateConfig)
    identity: IdentityConfig = Field(default_factory=IdentityConfig)
    matcher: MatcherConfig = Field(default_factory=MatcherConfig)
    registry: RegistryConfig = Field(default_factory=RegistryConfig)
    enrollment: EnrollmentConfig = Field(default_factory=EnrollmentConfig)
    visualization: VisualizationConfig = Field(default_factory=VisualizationConfig)
    web: WebConfig = Field(default_factory=WebConfig)
    base_dir: Path = Field(default=PROJECT_ROOT, exclude=True)

    def resolve_path(self, raw_path: Union[str, Path]) -> Path:
        """Resolve a configured relative path against the project root."""
        p = Path(raw_path)
        return p if p.is_absolute() else (self.base_dir / p)


def load_config(config_path: Optional[Union[str, Path]] = None) -> PoseIDConfig:
    """Load PoseID configuration from YAML, falling back to defaults if absent."""
    if config_path is None:
        candidate = PROJECT_ROOT / "config.yaml"
    else:
        candidate = Path(config_path)

    raw_data: Dict[str, Any] = {}
    if candidate.exists():
        with candidate.open("r", encoding="utf-8") as fh:
            loaded = yaml.safe_load(fh)
            if isinstance(loaded, dict):
                raw_data = loaded
        base_dir = candidate.resolve().parent
    else:
        base_dir = PROJECT_ROOT

    cfg = PoseIDConfig.model_validate(raw_data)
    cfg.base_dir = base_dir

    # Optional environment overrides (e.g. cloud / Modal low-latency presets)
    env_pose = os.environ.get("POSEID_POSE_MODEL", "").strip()
    if env_pose:
        cfg.perception.pose_model = env_pose
    env_imgsz = os.environ.get("POSEID_IMGSZ", "").strip()
    if env_imgsz.isdigit():
        cfg.perception.imgsz = max(160, int(env_imgsz))
    env_det = os.environ.get("POSEID_FACE_DET_SIZE", "").strip()
    if env_det.isdigit():
        dim = max(160, int(env_det))
        cfg.identity.face_det_size = (dim, dim)
    env_min_face = os.environ.get("POSEID_MIN_FACE_PX", "").strip()
    if env_min_face.isdigit():
        px = max(32, int(env_min_face))
        cfg.quality_gate.min_face_width = px
        cfg.quality_gate.min_face_height = px
    env_det_thresh = os.environ.get("POSEID_FACE_DET_THRESH", "").strip()
    if env_det_thresh:
        try:
            cfg.identity.face_det_thresh = float(min(0.95, max(0.1, float(env_det_thresh))))
        except ValueError:
            pass
    env_reverify = os.environ.get("POSEID_REVERIFY_INTERVAL", "").strip()
    if env_reverify.isdigit():
        cfg.identity.reverify_interval = max(1, int(env_reverify))

    return cfg


def detect_torch_device(preferred: str = "auto") -> str:
    """Auto-detect compute device in priority order: cuda -> mps -> cpu."""
    pref = preferred.strip().lower()
    try:
        import torch
    except ImportError:
        return "cpu"

    has_cuda = bool(torch.cuda.is_available())
    mps_backend = getattr(torch.backends, "mps", None)
    has_mps = bool(mps_backend is not None and torch.backends.mps.is_available())

    if pref == "cuda":
        return "cuda" if has_cuda else ("mps" if has_mps else "cpu")
    if pref == "mps":
        return "mps" if has_mps else ("cuda" if has_cuda else "cpu")
    if pref == "cpu":
        return "cpu"

    if has_cuda:
        return "cuda"
    if has_mps:
        return "mps"
    return "cpu"


def select_onnx_providers(
    preferred_providers: Optional[List[str]] = None,
    torch_device: Optional[str] = None,
) -> List[str]:
    """Resolve ONNX Runtime execution providers in priority order with CPU fallback."""
    try:
        import onnxruntime as ort

        available = list(ort.get_available_providers())
    except ImportError:
        return ["CPUExecutionProvider"]

    pref = [p.strip() for p in (preferred_providers or ["auto"]) if p.strip()]
    if pref and pref != ["auto"]:
        ordered = [p for p in pref if p in available]
        if "CPUExecutionProvider" in available and "CPUExecutionProvider" not in ordered:
            ordered.append("CPUExecutionProvider")
        return ordered or ["CPUExecutionProvider"]

    # Auto priority aligned with CUDA -> CoreML (Apple Silicon) -> CPU
    priority: List[str] = []
    if torch_device == "cpu":
        priority = ["CPUExecutionProvider"]
    else:
        for provider in ("CUDAExecutionProvider", "CoreMLExecutionProvider", "CPUExecutionProvider"):
            if provider in available:
                priority.append(provider)

    if not priority:
        priority = available[:1] if available else ["CPUExecutionProvider"]
    return priority
