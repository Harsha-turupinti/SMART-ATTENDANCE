"""Pydantic configuration schema.

Every configuration section is a Pydantic model with defaults, validation,
and documentation. The root ``AppConfig`` model is the single source of
truth for all system settings.
"""

from __future__ import annotations

import os
from typing import Any, Optional

from pydantic import BaseModel, ConfigDict, Field, model_validator


# ---------------------------------------------------------------------------
# Sub-sections
# ---------------------------------------------------------------------------


class SystemConfig(BaseModel):
    """Top-level system settings."""

    model_config = ConfigDict(extra="forbid")

    name: str = "smart-attendance"
    version: str = "0.1.0"
    log_level: str = Field(
        default="INFO",
        pattern=r"^(DEBUG|INFO|WARNING|ERROR|CRITICAL)$",
        description="Python logging level",
    )
    log_format: str = Field(
        default="text",
        pattern=r"^(json|text)$",
        description="Structured log output format",
    )


class CameraConfig(BaseModel):
    """Camera source configuration."""

    model_config = ConfigDict(extra="forbid")

    provider: str = Field(
        default="webcam",
        description="Camera provider type: webcam | ipcamera | rtsp | file",
    )
    device_id: int = Field(default=0, ge=0, description="USB camera device index")
    source: str = Field(
        default="",
        description="Camera source path/URL (for file/RTSP/IP providers)",
    )
    source_id: str = Field(
        default="camera_0",
        description="Unique camera identifier for multi-camera systems",
    )
    resolution: tuple[int, int] = Field(
        default=(1280, 720),
        description="Capture resolution (width, height)",
    )
    fps: int = Field(default=30, ge=1, le=120, description="Target capture FPS")
    backend: str = Field(
        default="auto",
        pattern=r"^(auto|dshow|msmf|v4l2|ffmpeg|any)$",
        description="Video capture backend",
    )
    buffer_size: int = Field(
        default=1,
        ge=1,
        le=10,
        description="Latest-frame buffer capacity (default 1)",
    )
    loop: bool = Field(
        default=False,
        description="Whether to loop video file sources indefinitely",
    )
    reconnect_attempts: int = Field(default=5, ge=0)
    reconnect_delay_seconds: float = Field(default=2.0, ge=0.0)
    rtsp_transport: str = Field(
        default="tcp",
        pattern=r"^(tcp|udp)$",
        description="RTSP transport protocol (tcp | udp)",
    )
    connect_timeout_seconds: float = Field(
        default=5.0,
        ge=0.5,
        le=60.0,
        description="Socket connection timeout for network streams",
    )
    read_timeout_seconds: float = Field(
        default=5.0,
        ge=0.5,
        le=60.0,
        description="Socket frame read timeout for network streams",
    )

    @model_validator(mode="before")
    @classmethod
    def _normalize_fields(cls, data: Any) -> Any:
        if isinstance(data, dict):
            # Create a shallow copy to modify safely
            data = dict(data)

            # Auto-fill source from RTSP_URL or CAMERA_RTSP_URL environment variable if empty
            if not data.get("source"):
                env_url = os.environ.get("RTSP_URL") or os.environ.get("CAMERA_RTSP_URL")
                if env_url:
                    data["source"] = env_url.strip()

            # Normalize device_index -> device_id
            if "device_index" in data and "device_id" not in data:
                data["device_id"] = data.pop("device_index")
            elif "device_index" in data:
                data.pop("device_index")

            # Normalize url -> source
            if "url" in data and "source" not in data:
                data["source"] = data.pop("url")
            elif "url" in data:
                data.pop("url")

            # Normalize requested_fps -> fps
            if "requested_fps" in data and "fps" not in data:
                data["fps"] = data.pop("requested_fps")
            elif "requested_fps" in data:
                data.pop("requested_fps")

            # Normalize width and height -> resolution
            if "width" in data and "height" in data and "resolution" not in data:
                data["resolution"] = (data.pop("width"), data.pop("height"))
            elif "width" in data and "height" in data:
                data.pop("width")
                data.pop("height")

        return data



class DetectionConfig(BaseModel):
    """Person detection configuration."""

    model_config = ConfigDict(extra="forbid")

    provider: str = Field(default="yolo", description="Detector provider name")
    model: str = Field(
        default="yolov8n.pt",
        description="Model file or identifier (e.g. yolov8n.pt, yolov8s.pt, yolo11n.pt)",
    )
    confidence_threshold: float = Field(default=0.5, ge=0.0, le=1.0)
    iou_threshold: float = Field(default=0.45, ge=0.0, le=1.0)
    classes: list[int] = Field(
        default=[0],
        description="COCO class IDs to detect (0 = person)",
    )
    device: str = Field(default="auto", description="auto | cpu | cuda:0")
    half_precision: bool = Field(default=False)
    input_size: int = Field(
        default=640,
        ge=32,
        le=1920,
        description="YOLO inference resolution (square, e.g. 640)",
    )
    max_detections: int = Field(
        default=100,
        ge=1,
        le=1000,
        description="Maximum person detections returned per frame",
    )
    warmup_frames: int = Field(
        default=2,
        ge=0,
        le=10,
        description="Number of dummy inference passes on initialize() for JIT warm-up",
    )


class TrackingConfig(BaseModel):
    """Multi-object tracking configuration."""

    model_config = ConfigDict(extra="forbid")

    provider: str = Field(
        default="bytetrack",
        description="Tracker provider name (bytetrack | botsort)",
    )
    high_thresh: float = Field(
        default=0.5,
        ge=0.0,
        le=1.0,
        description="First-stage high-confidence matching threshold",
    )
    low_thresh: float = Field(
        default=0.1,
        ge=0.0,
        le=1.0,
        description="Second-stage low-confidence matching threshold",
    )
    new_track_thresh: float = Field(
        default=0.6,
        ge=0.0,
        le=1.0,
        description="Minimum confidence to initiate a new track",
    )
    iou_threshold: float = Field(
        default=0.3,
        ge=0.0,
        le=1.0,
        description="IoU threshold for first-stage matching",
    )
    second_iou_threshold: float = Field(
        default=0.5,
        ge=0.0,
        le=1.0,
        description="IoU threshold for second-stage matching",
    )
    min_hits: int = Field(
        default=3,
        ge=1,
        le=50,
        description="Minimum detections before track is confirmed",
    )
    max_lost_frames: int = Field(
        default=30,
        ge=1,
        le=300,
        description="Frames before an unmatched track is deleted",
    )
    max_age: int = Field(
        default=30,
        ge=1,
        le=300,
        description="Frames before an unmatched track is deleted (alias for max_lost_frames)",
    )
    max_tracks: int = Field(
        default=200,
        ge=1,
        le=2000,
        description="Maximum active tracks allowed in tracker memory",
    )
    history_size: int = Field(
        default=30,
        ge=1,
        le=300,
        description="Maximum historical bounding box observations per track",
    )
    gmc_enabled: bool = Field(
        default=False,
        description="Global Motion Compensation (disabled for fixed camera)",
    )
    reid_enabled: bool = Field(
        default=False,
        description="Visual appearance feature extraction / ReID",
    )

    @model_validator(mode="before")
    @classmethod
    def _sync_age_fields(cls, data: Any) -> Any:
        if isinstance(data, dict):
            data = dict(data)
            if "max_age" in data and "max_lost_frames" not in data:
                data["max_lost_frames"] = data["max_age"]
            elif "max_lost_frames" in data and "max_age" not in data:
                data["max_age"] = data["max_lost_frames"]
        return data


class FaceDetectorConfig(BaseModel):
    """Face detector sub-configuration."""

    model_config = ConfigDict(extra="forbid")

    provider: str = Field(
        default="scrfd",
        description="Face detector provider: scrfd | yunet | mock",
    )
    model: str = Field(
        default="buffalo_sc",
        description="Model pack name or file path (e.g. buffalo_sc, buffalo_l, yunet)",
    )
    confidence_threshold: float = Field(default=0.5, ge=0.0, le=1.0)
    nms_threshold: float = Field(default=0.4, ge=0.0, le=1.0)
    input_size: tuple[int, int] = Field(default=(640, 640))
    device: str = Field(default="auto", description="auto | cpu | cuda:0")
    roi_padding_x: float = Field(
        default=0.15,
        ge=0.0,
        le=1.0,
        description="Horizontal ROI expansion ratio",
    )
    roi_padding_y_top: float = Field(
        default=0.05,
        ge=0.0,
        le=1.0,
        description="Headroom ROI expansion ratio",
    )
    roi_padding_y_bottom: float = Field(
        default=0.65,
        ge=0.1,
        le=1.0,
        description="Person upper-body ROI height ratio",
    )
    full_frame_fallback: bool = Field(
        default=False,
        description="Enable fallback full-frame face detection when track ROI yields no face",
    )
    schedule_interval_frames: int = Field(
        default=5,
        ge=1,
        le=60,
        description="Face detection frequency for stable confirmed tracks",
    )


class FaceQualityConfig(BaseModel):
    """Face quality thresholds."""

    model_config = ConfigDict(extra="forbid")

    min_score: float = Field(
        default=0.35,
        ge=0.0,
        le=1.0,
        description="Composite score threshold for acceptable quality",
    )
    min_face_size: int = Field(
        default=32,
        ge=1,
        description="Minimum face bounding box width/height in pixels",
    )
    max_pitch: float = Field(
        default=40.0,
        ge=0.0,
        le=90.0,
        description="Max allowable pitch angle (degrees)",
    )
    max_yaw: float = Field(
        default=45.0,
        ge=0.0,
        le=90.0,
        description="Max allowable yaw angle (degrees)",
    )
    max_roll: float = Field(
        default=40.0,
        ge=0.0,
        le=90.0,
        description="Max allowable roll angle (degrees)",
    )
    min_sharpness: float = Field(
        default=20.0,
        ge=0.0,
        description="Min Laplacian variance threshold for sharpness",
    )
    min_luminance: float = Field(
        default=25.0,
        ge=0.0,
        le=255.0,
        description="Min mean luminance (too dark threshold)",
    )
    max_luminance: float = Field(
        default=235.0,
        ge=0.0,
        le=255.0,
        description="Max mean luminance (overexposed threshold)",
    )
    max_occlusion: float = Field(
        default=0.55,
        ge=0.0,
        le=1.0,
        description="Max allowable occlusion score",
    )
    temporal_smoothing: bool = Field(
        default=True,
        description="Enable temporal smoothing/hysteresis per track",
    )
    smoothing_alpha: float = Field(
        default=0.5,
        ge=0.01,
        le=1.0,
        description="EMA smoothing factor for quality score",
    )


class FaceConfig(BaseModel):
    """Combined face detection + quality configuration."""

    model_config = ConfigDict(extra="forbid")

    detector: FaceDetectorConfig = Field(default_factory=FaceDetectorConfig)
    quality: FaceQualityConfig = Field(default_factory=FaceQualityConfig)


class PassiveLivenessConfig(BaseModel):
    """Passive PAD sub-configuration (Phase 5).

    Controls the MiniFASNet V2 deep-learning passive PAD signal.
    """

    model_config = ConfigDict(extra="forbid")

    enabled: bool = True
    model: str = Field(
        default="minifasnet_v2",
        description="PAD model identifier (minifasnet_v2)",
    )
    model_path: str = Field(
        default="models/anti_spoof",
        description="Directory containing ONNX model files",
    )
    threshold: float = Field(
        default=0.70,
        ge=0.0,
        le=1.0,
        description="Live threshold — score >= this → LIVE",
    )
    spoof_threshold: float = Field(
        default=0.35,
        ge=0.0,
        le=1.0,
        description="Spoof threshold — score <= this → SPOOF",
    )
    input_size: tuple[int, int] = Field(
        default=(80, 80),
        description="Model input dimensions (width, height)",
    )
    crop_scale: float = Field(
        default=2.7,
        ge=1.0,
        le=5.0,
        description="Face crop expansion factor for model input",
    )
    device: str = Field(
        default="cpu",
        description="ONNX execution provider: cpu | cuda",
    )
    diagnostic_logging: bool = Field(
        default=False,
        description="Enable verbose per-inference PAD score and probability logging",
    )


class TemporalLivenessConfig(BaseModel):
    """Temporal liveness sub-configuration (Phase 6).

    Controls multi-signal temporal evidence accumulation, buffer window sizing,
    motion/pose/score trajectory feature weights, and hysteresis state machine thresholds.
    """

    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    enabled: bool = True

    # Buffer settings
    window_duration_seconds: float = Field(default=5.0, ge=0.5, le=30.0, description="Rolling window duration in seconds")
    window_seconds: Optional[float] = Field(default=None, ge=0.1, le=30.0, description="Legacy alias for window_duration_seconds")
    min_observations: int = Field(default=8, ge=2, description="Minimum observations before transitioning from COLLECTING to EVALUATING")
    max_observations: int = Field(default=90, ge=10, description="Maximum observations stored in track buffer")
    sampling_interval_ms: float = Field(default=100.0, ge=10.0, le=1000.0, description="Minimum interval between evaluations in ms")

    # Decision thresholds
    live_score_threshold: float = Field(default=0.65, ge=0.0, le=1.0, description="Threshold for live classification")
    spoof_score_threshold: float = Field(default=0.40, ge=0.0, le=1.0, description="Threshold below which trajectory is spoof")
    consecutive_live_required: int = Field(default=3, ge=1, description="Number of consecutive live evaluations required for TEMPORAL_LIVE")
    consecutive_spoof_required: int = Field(default=2, ge=1, description="Number of consecutive spoof evaluations required for TEMPORAL_SPOOF unless high-confidence attack detected")
    live_hysteresis_decay_seconds: float = Field(default=3.0, ge=0.5, le=10.0, description="Duration in seconds an established TEMPORAL_LIVE state is held during transient motion dips")
    static_spoof_timeout_seconds: float = Field(default=2.5, ge=1.0, le=10.0, description="Duration a static/rigid face without passive bona fide confirmation must persist before escalating to spoof")

    # Feature weights (must sum to ~1.0)
    weight_bbox_motion: float = Field(default=0.20, ge=0.0, le=1.0, description="Weight for bbox motion dynamics")
    weight_pose_dynamics: float = Field(default=0.25, ge=0.0, le=1.0, description="Weight for head pose variation")
    weight_pad_consistency: float = Field(default=0.40, ge=0.0, le=1.0, description="Weight for Phase 5 PAD score consistency")
    weight_track_stability: float = Field(default=0.15, ge=0.0, le=1.0, description="Weight for track continuity and stability")

    # Security thresholds
    min_pad_consistent_frames: int = Field(default=5, ge=1, description="Frames required to check PAD consistency")
    spoof_pad_fraction_threshold: float = Field(default=0.40, ge=0.0, le=1.0, description="Fraction of spoof PAD frames triggering TEMPORAL_SPOOF")
    live_pad_fraction_threshold: float = Field(default=0.60, ge=0.0, le=1.0, description="Fraction of live PAD frames needed for high live confidence")

    # TTL
    result_ttl_seconds: float = Field(default=5.0, ge=0.5, description="TTL before an unobserved track evaluation expires back to COLLECTING")

    # Camera motion compensation
    camera_motion_compensation: bool = True
    global_motion_threshold_px: float = Field(default=8.0, ge=0.0, description="Bbox shift threshold indicating global camera motion")

    # Debug
    diagnostic_logging: bool = False

    @model_validator(mode="after")
    def sync_window_seconds(self) -> "TemporalLivenessConfig":
        if self.window_seconds is not None:
            object.__setattr__(self, "window_duration_seconds", self.window_seconds)
        return self


class MotionLivenessConfig(BaseModel):
    """Motion signal sub-configuration."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = True
    min_motion_score: float = Field(default=0.1, ge=0.0, le=1.0)


class TextureLivenessConfig(BaseModel):
    """Texture analysis sub-configuration (Phase 5).

    Controls the classical CV texture-based liveness signal
    (LBP histogram + FFT moiré + color analysis).
    """

    model_config = ConfigDict(extra="forbid")

    enabled: bool = True
    lbp_radius: int = Field(
        default=1,
        ge=1,
        le=5,
        description="LBP circular neighbor radius",
    )
    lbp_points: int = Field(
        default=8,
        ge=4,
        le=24,
        description="Number of LBP neighbor sample points",
    )
    fft_threshold: float = Field(
        default=0.15,
        ge=0.0,
        le=1.0,
        description="Moiré frequency energy threshold for screen detection",
    )
    min_score: float = Field(
        default=0.5,
        ge=0.0,
        le=1.0,
        description="Minimum texture score to classify as live",
    )


class ActiveChallengeConfig(BaseModel):
    """Active challenge-response sub-configuration."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = False


class LivenessAggregationConfig(BaseModel):
    """Liveness signal aggregation configuration."""

    model_config = ConfigDict(extra="forbid")

    strategy: str = Field(
        default="weighted",
        pattern=r"^(weighted|voting|threshold)$",
    )
    min_confidence: float = Field(default=0.6, ge=0.0, le=1.0)
    require_temporal: bool = True


class LivenessConfig(BaseModel):
    """Complete liveness / anti-spoofing configuration."""

    model_config = ConfigDict(extra="forbid")

    provider: str = Field(default="custom_multi_signal")
    passive: PassiveLivenessConfig = Field(default_factory=PassiveLivenessConfig)
    temporal: TemporalLivenessConfig = Field(default_factory=TemporalLivenessConfig)
    motion: MotionLivenessConfig = Field(default_factory=MotionLivenessConfig)
    texture: TextureLivenessConfig = Field(default_factory=TextureLivenessConfig)
    active_challenge: ActiveChallengeConfig = Field(default_factory=ActiveChallengeConfig)
    aggregation: LivenessAggregationConfig = Field(
        default_factory=LivenessAggregationConfig,
    )


class RecognitionConfig(BaseModel):
    """Face recognition configuration (Phase 7)."""

    model_config = ConfigDict(extra="forbid")

    provider: str = Field(default="arcface")
    model: str = Field(default="buffalo_sc")
    model_path: Optional[str] = Field(
        default=None,
        description="Path to ONNX recognition model (auto-resolves w600k_mbf.onnx if None)",
    )
    device: str = Field(default="cpu")
    gallery_path: Optional[str] = Field(
        default=None,
        description="Path to local student gallery JSON/NPZ file",
    )
    similarity_threshold: float = Field(
        default=0.45,
        ge=0.0,
        le=1.0,
        description="Minimum cosine similarity for identity match",
    )
    margin_threshold: float = Field(
        default=0.08,
        ge=0.0,
        description="Minimum gap between top-1 and top-2 similarity to prevent ambiguity",
    )
    min_quality_for_recognition: float = Field(
        default=0.50,
        ge=0.0,
        le=1.0,
        description="Minimum face quality score required to attempt recognition",
    )
    max_candidates: int = Field(default=5, ge=1)
    temporal_confirmation_count: int = Field(
        default=3,
        ge=1,
        description="Consecutive consistent recognitions required for IDENTIFIED state",
    )
    temporal_window_seconds: float = Field(
        default=5.0,
        ge=0.5,
        description="Rolling observation history window per track",
    )
    stale_timeout_seconds: float = Field(
        default=30.0,
        ge=1.0,
        description="Time after which an inactive track identity is marked STALE",
    )
    batch_size: int = Field(default=16, ge=1)
    schedule_interval_frames: int = Field(
        default=5,
        ge=1,
        description="Frames between recognition evaluations for confirmed stable tracks",
    )
    require_liveness: bool = Field(
        default=True,
        description="Fail-closed liveness gating: presentation attacks cannot be attendance-eligible",
    )


class EvidenceConfig(BaseModel):
    """Evidence fusion configuration (Phase 8)."""

    model_config = ConfigDict(extra="forbid")

    provider: str = Field(default="two_stage")

    # Modality requirements
    require_identity: bool = True
    require_passive_pad: bool = True
    require_temporal_liveness: bool = True
    require_quality: bool = True
    require_liveness: bool = True  # Legacy alias for require_passive_pad

    # Safety gate policies (Stage A)
    reject_on_passive_spoof: bool = True
    reject_on_temporal_spoof: bool = True
    reject_on_identity_ambiguity: bool = True
    reject_on_missing_critical_evidence: bool = True

    # Thresholds
    min_observations: int = Field(default=3, ge=1)
    min_identity_observations: int = Field(default=3, ge=1)
    min_liveness_observations: int = Field(default=3, ge=1)
    confidence_threshold: float = Field(default=0.70, ge=0.0, le=1.0)
    identity_consistency_threshold: float = Field(default=0.75, ge=0.0, le=1.0)
    min_quality_score: float = Field(default=0.45, ge=0.0, le=1.0)

    # Temporal windows and staleness
    temporal_window_seconds: float = Field(default=10.0, ge=0.5)
    stale_evidence_ttl_seconds: float = Field(default=5.0, ge=0.5)
    min_observation_interval_seconds: float = Field(
        default=0.10, ge=0.0, description="Independence-aware temporal downsampling"
    )
    max_observations_per_track: int = Field(default=60, ge=5)

    # Hysteresis & Identity switching
    identity_hysteresis_seconds: float = Field(default=3.0, ge=0.0)
    allow_reidentification_after_seconds: float = Field(default=5.0, ge=0.0)
    contradiction_threshold: int = Field(default=3, ge=1)

    # Metadata & Versioning
    policy_version: str = "1.0.0"
    fusion_version: str = "1.0.0"


class QuickAttendanceConfig(BaseModel):
    """Quick-mode (One-Click) attendance sub-configuration."""

    model_config = ConfigDict(extra="forbid")

    observation_seconds: int = Field(default=15, ge=1)
    min_evidence_score: float = Field(default=0.7, ge=0.0, le=1.0)
    observation_window_seconds: float = Field(default=15.0, ge=1.0)
    min_valid_observations: int = Field(default=3, ge=1)
    min_evidence_duration_seconds: float = Field(default=1.0, ge=0.0)
    auto_finalize: bool = True


class ContinuousAttendanceConfig(BaseModel):
    """Continuous-mode attendance sub-configuration."""

    model_config = ConfigDict(extra="forbid")

    check_interval_seconds: int = Field(default=30, ge=1)
    late_arrival_enabled: bool = True
    departure_detection_enabled: bool = True
    re_verification_interval_seconds: int = Field(default=300, ge=1)
    temporary_unobserved_grace_seconds: float = Field(default=30.0, ge=1.0)
    departure_timeout_seconds: float = Field(default=120.0, ge=1.0)


class AttendanceVerificationConfig(BaseModel):
    """Attendance evidence verification thresholds."""

    model_config = ConfigDict(extra="forbid")

    min_valid_observations: int = Field(default=3, ge=1)
    min_evidence_duration_seconds: float = Field(default=1.0, ge=0.0)
    min_identity_consistency: float = Field(default=0.75, ge=0.0, le=1.0)
    min_evidence_score: float = Field(default=0.70, ge=0.0, le=1.0)
    max_evidence_age_seconds: float = Field(default=5.0, ge=0.5)


class AttendanceSecurityConfig(BaseModel):
    """Fail-closed security controls for attendance decisions."""

    model_config = ConfigDict(extra="forbid")

    require_bona_fide: bool = True
    require_temporal_live: bool = True
    reject_on_spoof: bool = True
    reject_on_ambiguity: bool = True
    fail_closed: bool = True


class AttendanceConfig(BaseModel):
    """Attendance engine configuration."""

    model_config = ConfigDict(extra="forbid")

    provider: str = Field(default="production")
    mode: str = Field(
        default="quick",
        pattern=r"^(quick|continuous|one_click)$",
    )
    quick: QuickAttendanceConfig = Field(default_factory=QuickAttendanceConfig)
    continuous: ContinuousAttendanceConfig = Field(
        default_factory=ContinuousAttendanceConfig,
    )
    verification: AttendanceVerificationConfig = Field(
        default_factory=AttendanceVerificationConfig,
    )
    security: AttendanceSecurityConfig = Field(
        default_factory=AttendanceSecurityConfig,
    )

    policy_version: str = "1.0.0"
    engine_version: str = "1.0.0"

    @model_validator(mode="after")
    def validate_departure_policy(self) -> "AttendanceConfig":
        if self.continuous.departure_timeout_seconds < self.continuous.temporary_unobserved_grace_seconds:
            raise ValueError(
                f"departure_timeout_seconds ({self.continuous.departure_timeout_seconds}) "
                f"must be >= temporary_unobserved_grace_seconds ({self.continuous.temporary_unobserved_grace_seconds})"
            )
        return self


class MonitoringConfig(BaseModel):
    """Monitoring and observability configuration."""

    model_config = ConfigDict(extra="forbid")

    metrics_enabled: bool = True
    metrics_interval_seconds: float = Field(default=5.0, ge=0.1)
    performance_logging: bool = True


class VisualizationConfig(BaseModel):
    """Visualization overlay configuration."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = True
    show_tracks: bool = True
    show_faces: bool = True
    show_liveness: bool = True
    show_identity: bool = True
    show_fps: bool = True
    show_metrics: bool = True
    show_pad_status: bool = True
    show_pad_scores: bool = True
    show_face_quality: bool = True
    pad_info_level: str = Field(
        default="detailed",
        pattern=r"^(simple|detailed)$",
    )
    pad_ttl_seconds: float = Field(default=3.0, ge=0.1, le=60.0)
    pad_position: str = Field(
        default="beside",
        pattern=r"^(beside|top|auto)$",
    )
    highlight_spoof_box: bool = True
    show_pad_debug_crop: bool = Field(
        default=False,
        description="Display picture-in-picture PAD face crop and 80x80 model input",
    )


# ---------------------------------------------------------------------------
# Root configuration
# ---------------------------------------------------------------------------


class AppConfig(BaseModel):
    """Root application configuration.

    Validated at startup. Invalid configs fail loudly with clear error messages.
    """

    model_config = ConfigDict(extra="forbid")

    system: SystemConfig = Field(default_factory=SystemConfig)
    camera: CameraConfig = Field(default_factory=CameraConfig)
    detection: DetectionConfig = Field(default_factory=DetectionConfig)
    tracking: TrackingConfig = Field(default_factory=TrackingConfig)
    face: FaceConfig = Field(default_factory=FaceConfig)
    liveness: LivenessConfig = Field(default_factory=LivenessConfig)
    recognition: RecognitionConfig = Field(default_factory=RecognitionConfig)
    evidence: EvidenceConfig = Field(default_factory=EvidenceConfig)
    attendance: AttendanceConfig = Field(default_factory=AttendanceConfig)
    monitoring: MonitoringConfig = Field(default_factory=MonitoringConfig)
    visualization: VisualizationConfig = Field(default_factory=VisualizationConfig)
