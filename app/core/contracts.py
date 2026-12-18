"""Strongly-typed data contracts for inter-component communication.

Every piece of data flowing between pipeline components is a Pydantic model.
No raw dicts. All models are immutable (frozen) once created.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Optional

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.core.types import (
    AttackType,
    AttendanceEventType,
    AttendanceReasonCode,
    AttendanceSessionState,
    AttendanceStatus,
    BlurState,
    CameraHealthState,
    DetectionSecurityState,
    EvidenceOverallState,
    EvidenceReasonCode,
    ExposureState,
    FaceProcessingStatus,
    FaceQualityLevel,
    IdentityEvidenceState,
    LivenessEvidenceState,
    LivenessState,
    ObservationType,
    PadDecision,
    PersonState,
    PoseState,
    RecognitionState,
    SignalName,
    StudentAttendanceState,
    StudentId,
    TemporalLivenessState,
    TrackId,
    TrackingEvidenceState,
    TrackStability,
    TrackState,
)


# ---------------------------------------------------------------------------
# Pydantic configuration allowing numpy arrays in models
# ---------------------------------------------------------------------------

class _NumpyConfig(BaseModel):
    """Base model that allows arbitrary types (for numpy arrays)."""

    model_config = ConfigDict(
        frozen=True,
        arbitrary_types_allowed=True,
        extra="forbid",
    )


# ---------------------------------------------------------------------------
# Frame
# ---------------------------------------------------------------------------


class Frame(_NumpyConfig):
    """A single captured video frame with metadata.

    Attributes:
        image: The raw image as a numpy array (H, W, C) BGR.
        timestamp: Capture timestamp (UTC).
        sequence_number: Monotonically increasing frame counter.
        source_id: Identifier of the camera source.
        capture_latency_ms: Optional measured capture latency in milliseconds.
        resolution: Optional (width, height) resolution tuple.
    """

    image: np.ndarray
    timestamp: datetime
    sequence_number: int = Field(ge=0)
    source_id: str = "default"
    capture_latency_ms: Optional[float] = Field(default=None, ge=0.0)
    resolution: Optional[tuple[int, int]] = None

    @property
    def frame_id(self) -> int:
        """Alias for sequence_number."""
        return self.sequence_number

    @property
    def age_ms(self) -> float:
        """Calculate age of frame in milliseconds relative to current UTC time."""
        now = datetime.now(timezone.utc)
        ts = self.timestamp if self.timestamp.tzinfo is not None else self.timestamp.replace(tzinfo=timezone.utc)
        return max(0.0, (now - ts).total_seconds() * 1000.0)

    @property
    def width(self) -> int:
        return int(self.image.shape[1]) if self.image is not None and self.image.ndim >= 2 else 0

    @property
    def height(self) -> int:
        return int(self.image.shape[0]) if self.image is not None and self.image.ndim >= 2 else 0


# ---------------------------------------------------------------------------
# Detection
# ---------------------------------------------------------------------------


class BoundingBox(BaseModel):
    """Axis-aligned bounding box in pixel coordinates.

    Coordinates are absolute (not normalized).
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    x1: float = Field(description="Left edge")
    y1: float = Field(description="Top edge")
    x2: float = Field(description="Right edge")
    y2: float = Field(description="Bottom edge")

    @property
    def width(self) -> float:
        return self.x2 - self.x1

    @property
    def height(self) -> float:
        return self.y2 - self.y1

    @property
    def area(self) -> float:
        return max(0.0, self.width) * max(0.0, self.height)

    @property
    def center(self) -> tuple[float, float]:
        return ((self.x1 + self.x2) / 2, (self.y1 + self.y2) / 2)


class PersonDetection(BaseModel):
    """A single detected person in a frame.

    Attributes:
        bbox: Bounding box of the person.
        confidence: Detection confidence in [0, 1].
        class_id: Detection class (always 0 = person).
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    bbox: BoundingBox
    confidence: float = Field(ge=0.0, le=1.0)
    class_id: int = 0


class DetectionResult(BaseModel):
    """Typed output of a single detection inference pass.

    Propagates ``frame_id``, ``timestamp``, and ``source_id`` from the input
    ``Frame`` so that downstream consumers (Phase 3 tracker) can correlate
    detections to the exact originating frame without holding a reference to
    the potentially large image array.

    Attributes:
        frame_id: Sequence number of the originating frame (= Frame.sequence_number).
        timestamp: Capture timestamp of the originating frame (UTC).
        source_id: Camera source identifier of the originating frame.
        detections: List of detected persons — no tracking IDs, no face data.
        inference_ms: Measured wall-clock inference time in milliseconds.
        frame_width: Width of the originating frame in pixels.
        frame_height: Height of the originating frame in pixels.
        model_name: Name/version of the model that produced these detections.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    frame_id: int = Field(ge=0, description="Originating Frame.sequence_number")
    timestamp: datetime = Field(description="Originating Frame.timestamp (UTC)")
    source_id: str = Field(default="default", description="Originating Frame.source_id")
    detections: list[PersonDetection] = Field(default_factory=list)
    inference_ms: float = Field(ge=0.0, default=0.0, description="Inference wall-clock time (ms)")
    frame_width: int = Field(ge=0, default=0)
    frame_height: int = Field(ge=0, default=0)
    model_name: str = Field(default="", description="Detector model identifier")

    @property
    def person_count(self) -> int:
        """Number of persons detected in this result."""
        return len(self.detections)

    @classmethod
    def from_frame(
        cls,
        frame: "Frame",
        detections: "list[PersonDetection]",
        inference_ms: float = 0.0,
        model_name: str = "",
    ) -> "DetectionResult":
        """Convenience constructor that propagates metadata from the source Frame."""
        return cls(
            frame_id=frame.sequence_number,
            timestamp=frame.timestamp,
            source_id=frame.source_id,
            detections=detections,
            inference_ms=inference_ms,
            frame_width=frame.width,
            frame_height=frame.height,
            model_name=model_name,
        )




# ---------------------------------------------------------------------------
# Tracking
# ---------------------------------------------------------------------------


class Track(BaseModel):
    """A persistent multi-frame track for a detected person.

    ``track_id`` is a VISION-SYSTEM identifier. It is NOT a student identity.

    Attributes:
        track_id: Unique track identifier assigned by the tracker.
        bbox: Current bounding box.
        confidence: Latest detection confidence.
        age: Number of frames since track creation.
        hits: Number of frames where the track was matched to a detection.
        time_since_update: Frames since last matched detection.
        state: Current state in the person lifecycle.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    track_id: TrackId
    bbox: BoundingBox
    confidence: float = Field(ge=0.0, le=1.0, default=0.0)
    age: int = Field(ge=0, default=0)
    hits: int = Field(ge=0, default=0)
    time_since_update: int = Field(ge=0, default=0)
    state: PersonState = PersonState.NEW


class TrackObservation(BaseModel):
    """A single timestamped bounding box observation for a track.

    Used in bounded history to assess trajectory, velocity, and temporal stability.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    frame_id: int = Field(ge=0)
    timestamp: datetime
    bbox: BoundingBox
    confidence: float = Field(ge=0.0, le=1.0)
    observation_type: ObservationType = ObservationType.DETECTED


class PersonTrack(BaseModel):
    """A rich, persistent multi-frame track for a detected person (Phase 3).

    ``track_id`` is a vision-system ephemeral identifier scoped to a source and session.
    It is STRICTLY NOT a student identifier (TrackId != StudentId).

    Attributes:
        track_id: Unique track identifier assigned by the tracker.
        source_id: Camera identifier this track originated from.
        bbox: Current bounding box (either detected or predicted).
        confidence: Current detection or track confidence.
        track_state: Association lifecycle state (TENTATIVE, CONFIRMED, LOST, REMOVED).
        observation_type: Whether current box is DETECTED or PREDICTED (coasting).
        age: Total frames since track was first created.
        hits: Total number of frames with a matched detection.
        consecutive_hits: Consecutive frames with a matched detection without missing.
        consecutive_misses: Frames since last matched detection (coasting counter).
        time_since_update: Alias/equivalent for consecutive_misses.
        state: High-level person lifecycle state (defaults to PersonState.NEW).
        first_seen_timestamp: UTC timestamp when track was first initiated.
        last_seen_timestamp: UTC timestamp of most recent matched detection.
        velocity: Estimated velocity (vx, vy) in pixels/frame from Kalman filter.
        history: Bounded list of recent TrackObservations.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    track_id: TrackId
    source_id: str = "default"
    bbox: BoundingBox
    confidence: float = Field(ge=0.0, le=1.0, default=0.0)
    track_state: TrackState = TrackState.TENTATIVE
    observation_type: ObservationType = ObservationType.DETECTED
    age: int = Field(ge=0, default=0)
    hits: int = Field(ge=0, default=0)
    consecutive_hits: int = Field(ge=0, default=0)
    consecutive_misses: int = Field(ge=0, default=0)
    time_since_update: int = Field(ge=0, default=0)
    state: PersonState = PersonState.NEW
    first_seen_timestamp: Optional[datetime] = None
    last_seen_timestamp: Optional[datetime] = None
    velocity: tuple[float, float] = (0.0, 0.0)
    history: list[TrackObservation] = Field(default_factory=list)

    @property
    def is_confirmed(self) -> bool:
        """True if the track has transitioned to CONFIRMED state."""
        return self.track_state == TrackState.CONFIRMED

    @property
    def is_lost(self) -> bool:
        """True if the track is coasting without detections."""
        return self.track_state == TrackState.LOST

    @property
    def track_confidence(self) -> float:
        """Composite confidence score based on detection confidence and hit consistency."""
        hit_ratio = self.hits / max(1, self.age)
        return float(np.clip(0.6 * self.confidence + 0.4 * hit_ratio, 0.0, 1.0))

    def to_legacy_track(self) -> Track:
        """Convert to the legacy Track model for backward compatibility with downstream mocks."""
        return Track(
            track_id=self.track_id,
            bbox=self.bbox,
            confidence=self.confidence,
            age=self.age,
            hits=self.hits,
            time_since_update=self.time_since_update,
            state=self.state,
        )


class TrackingResult(BaseModel):
    """Typed output of a single tracker update pass.

    Maintains complete end-to-end lineage from the original Frame and DetectionResult.

    Attributes:
        frame_id: Sequence number of originating Frame.
        timestamp: Capture timestamp (UTC).
        source_id: Originating camera source ID.
        tracks: List of active/confirmed/tentative PersonTrack objects.
        tracker_name: Name of the tracker algorithm (e.g. 'bytetrack', 'botsort').
        update_ms: Tracker compute latency in milliseconds.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    frame_id: int = Field(ge=0)
    timestamp: datetime
    source_id: str = "default"
    tracks: list[PersonTrack] = Field(default_factory=list)
    tracker_name: str = ""
    update_ms: float = Field(ge=0.0, default=0.0)

    @property
    def active_count(self) -> int:
        """Number of active tracks (tentative + confirmed + lost)."""
        return len(self.tracks)

    @property
    def confirmed_count(self) -> int:
        """Number of confirmed tracks."""
        return sum(1 for t in self.tracks if t.track_state == TrackState.CONFIRMED)

    @property
    def tentative_count(self) -> int:
        """Number of tentative tracks."""
        return sum(1 for t in self.tracks if t.track_state == TrackState.TENTATIVE)

    @property
    def lost_count(self) -> int:
        """Number of lost (coasting) tracks."""
        return sum(1 for t in self.tracks if t.track_state == TrackState.LOST)

    @property
    def confirmed_tracks(self) -> list[PersonTrack]:
        """Convenience accessor for confirmed tracks only."""
        return [t for t in self.tracks if t.track_state == TrackState.CONFIRMED]

    @property
    def active_tracks(self) -> list[PersonTrack]:
        """Convenience accessor for all active tracks."""
        return self.tracks


# ---------------------------------------------------------------------------
# Face
# ---------------------------------------------------------------------------


class Landmark(BaseModel):
    """A single facial landmark point."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    x: float
    y: float
    name: Optional[str] = None
    score: Optional[float] = None

    @property
    def as_tuple(self) -> tuple[float, float]:
        return (self.x, self.y)


class FaceDetection(BaseModel):
    """A detected face within a person's bounding box.

    Attributes:
        bbox: Bounding box of the face in frame coordinates.
        confidence: Detection confidence in [0, 1].
        landmarks: Optional 5-point facial landmarks (eyes, nose, mouth).
        track_id: The vision track this face belongs to.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    bbox: BoundingBox
    confidence: float = Field(ge=0.0, le=1.0)
    landmarks: Optional[list[Landmark]] = None
    track_id: Optional[TrackId] = None

    @property
    def width(self) -> float:
        return self.bbox.width

    @property
    def height(self) -> float:
        return self.bbox.height

    @property
    def area(self) -> float:
        return self.bbox.area

    @property
    def center(self) -> tuple[float, float]:
        return self.bbox.center

    @property
    def landmarks_5point(self) -> Optional[list[tuple[float, float]]]:
        if self.landmarks is None:
            return None
        return [lm.as_tuple for lm in self.landmarks]


class FaceQuality(BaseModel):
    """Quality assessment of a detected face.

    Used to gate downstream processing — low-quality faces are not sent
    to recognition or liveness.

    Attributes:
        score: Overall quality score in [0, 1].
        level: Categorical quality level.
        sharpness: Image sharpness score.
        brightness: Illumination score.
        yaw: Estimated head yaw in degrees.
        pitch: Estimated head pitch in degrees.
        roll: Estimated head roll in degrees.
        face_size: Face bounding box area in pixels.
        occlusion_score: Estimated occlusion in [0, 1] (0 = no occlusion).
        is_usable: Whether the face meets minimum quality requirements.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    score: float = Field(ge=0.0, le=1.0)
    level: FaceQualityLevel = FaceQualityLevel.UNUSABLE
    sharpness: float = Field(ge=0.0, le=1.0, default=0.0)
    brightness: float = Field(ge=0.0, le=1.0, default=0.5)
    yaw: float = 0.0
    pitch: float = 0.0
    roll: float = 0.0
    face_size: float = Field(ge=0.0, default=0.0)
    occlusion_score: float = Field(ge=0.0, le=1.0, default=0.0)
    is_usable: bool = False


class FaceQualityResult(BaseModel):
    """Comprehensive 7-signal face quality assessment result (Phase 4).

    Attributes:
        score: Overall composite quality score in [0, 1].
        level: Categorical quality level (EXCELLENT, GOOD, ACCEPTABLE, POOR, UNUSABLE).
        sharpness: Focus measure score (variance of Laplacian).
        blur_state: Blur classification (GOOD, ACCEPTABLE, BLURRY, SEVERELY_BLURRY).
        brightness: Mean luminance score in [0, 255].
        exposure_state: Exposure classification (ACCEPTABLE, TOO_DARK, TOO_BRIGHT).
        yaw: Estimated head yaw in degrees (negative = left, positive = right).
        pitch: Estimated head pitch in degrees (negative = down, positive = up).
        roll: Estimated head roll in degrees (in-plane tilt).
        pose_state: Pose classification (FRONTAL, SLIGHTLY_ANGLED, ANGLED, EXTREME).
        face_size: Face area in pixels.
        occlusion_score: Estimated occlusion ratio in [0, 1].
        landmarks_valid: Whether the 5 landmarks are geometrically plausible.
        is_usable: Master gate for downstream suitability.
        ready_for_liveness: Eligibility for Phase 5 liveness analysis.
        ready_for_recognition: Eligibility for Phase 8 face recognition.
        flags: Explanatory defect flags (e.g. TOO_SMALL, BLURRY, EXTREME_POSE).
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    score: float = Field(ge=0.0, le=1.0)
    level: FaceQualityLevel = FaceQualityLevel.UNUSABLE
    sharpness: float = Field(ge=0.0, default=0.0)
    blur_state: BlurState = BlurState.ACCEPTABLE
    brightness: float = Field(ge=0.0, le=255.0, default=128.0)
    exposure_state: ExposureState = ExposureState.ACCEPTABLE
    yaw: float = 0.0
    pitch: float = 0.0
    roll: float = 0.0
    pose_state: PoseState = PoseState.FRONTAL
    face_size: float = Field(ge=0.0, default=0.0)
    occlusion_score: float = Field(ge=0.0, le=1.0, default=0.0)
    landmarks_valid: bool = True
    is_usable: bool = False
    ready_for_liveness: bool = False
    ready_for_recognition: bool = False
    flags: list[str] = Field(default_factory=list)

    @model_validator(mode="before")
    @classmethod
    def _normalize_quality_aliases(cls, data: Any) -> Any:
        if isinstance(data, dict):
            if "overall_score" in data and "score" not in data:
                data["score"] = data.pop("overall_score")
            elif "overall_score" in data:
                data.pop("overall_score")
            if "face_size" in data:
                fs = data["face_size"]
                if isinstance(fs, (tuple, list)) and len(fs) >= 2:
                    data["face_size"] = float(fs[0] * fs[1])
                elif not isinstance(fs, (int, float)):
                    data["face_size"] = 0.0
            if "level" not in data and "score" in data:
                data["level"] = FaceQualityLevel.from_score(float(data["score"]))
        return data

    @property
    def overall_score(self) -> float:
        return self.score

    @property
    def pose_score(self) -> float:
        penalty = (abs(self.yaw) / 60.0 + abs(self.pitch) / 45.0 + abs(self.roll) / 45.0) / 3.0
        return float(max(0.0, min(1.0, 1.0 - penalty)))

    @property
    def contrast(self) -> float:
        return 0.0

    def to_legacy_quality(self) -> FaceQuality:
        """Convert to legacy FaceQuality model for backward compatibility."""
        return FaceQuality(
            score=self.score,
            level=self.level,
            sharpness=min(1.0, self.sharpness / 250.0),
            brightness=min(1.0, self.brightness / 255.0),
            yaw=self.yaw,
            pitch=self.pitch,
            roll=self.roll,
            face_size=self.face_size,
            occlusion_score=self.occlusion_score,
            is_usable=self.is_usable,
        )


class FaceObservation(_NumpyConfig):
    """A strongly typed facial observation associated with a vision track (Phase 4).

    Binds together face localization, 5-point landmarks, comprehensive quality assessment,
    and lineage to the originating frame and Track ID.

    Attributes:
        track_id: Vision track identifier this face belongs to.
        frame_id: Originating sequence number (= Frame.sequence_number).
        timestamp: Capture timestamp (UTC).
        source_id: Camera identifier of originating frame.
        face_bbox: Face bounding box in full-frame pixel coordinates.
        detection_confidence: Raw detector confidence in [0, 1].
        landmarks: 5-point facial landmarks in full-frame coordinates.
        quality: Comprehensive FaceQualityResult assessment.
        processing_status: Execution status for this track.
        roi_bbox: Optional bounding box of the person ROI crop used for detection.
        face_crop: Optional in-memory cropped face image (H, W, C) BGR.
    """

    track_id: Optional[TrackId] = None
    frame_id: int = Field(ge=0, default=0)
    timestamp: Optional[datetime] = None
    source_id: str = "default"
    face_bbox: BoundingBox
    detection_confidence: float = Field(ge=0.0, le=1.0, default=1.0)
    landmarks: Optional[list[Landmark]] = None
    quality: Optional[FaceQualityResult] = None
    processing_status: FaceProcessingStatus = FaceProcessingStatus.FACE_DETECTED
    roi_bbox: Optional[BoundingBox] = None
    face_crop: Optional[np.ndarray] = None

    @model_validator(mode="before")
    @classmethod
    def _normalize_observation_aliases(cls, data: Any) -> Any:
        if isinstance(data, dict):
            if "bbox" in data and "face_bbox" not in data:
                data["face_bbox"] = data.pop("bbox")
            if "confidence" in data and "detection_confidence" not in data:
                data["detection_confidence"] = data.pop("confidence")
            if "source_frame_id" in data and "frame_id" not in data:
                data["frame_id"] = data.pop("source_frame_id")
            if data.get("timestamp") is None:
                data["timestamp"] = datetime.now(timezone.utc)
        return data

    @property
    def bbox(self) -> BoundingBox:
        return self.face_bbox

    @property
    def confidence(self) -> float:
        return self.detection_confidence

    @property
    def face_size(self) -> tuple[float, float]:
        return (self.face_bbox.width, self.face_bbox.height)

    @property
    def face_area(self) -> float:
        return self.face_bbox.area

    @property
    def face_center(self) -> tuple[float, float]:
        return self.face_bbox.center

    @property
    def quality_score(self) -> float:
        return self.quality.score if self.quality is not None else 0.0

    @property
    def quality_flags(self) -> list[str]:
        return self.quality.flags if self.quality is not None else []

    @property
    def is_usable(self) -> bool:
        return self.quality.is_usable if self.quality is not None else False

    @property
    def ready_for_liveness(self) -> bool:
        return self.quality.ready_for_liveness if self.quality is not None else False

    @property
    def ready_for_recognition(self) -> bool:
        return self.quality.ready_for_recognition if self.quality is not None else False

    def to_face_detection(self) -> FaceDetection:
        """Convert to legacy FaceDetection for downstream compatibility."""
        return FaceDetection(
            bbox=self.face_bbox,
            confidence=self.detection_confidence,
            landmarks=self.landmarks,
            track_id=self.track_id,
        )


class FaceAnalysisResult(BaseModel):
    """Typed output of a single frame face processing pass (Phase 4).

    Attributes:
        frame_id: Sequence number of the originating frame.
        timestamp: Capture timestamp of originating frame (UTC).
        source_id: Originating camera source identifier.
        observations: List of FaceObservation objects for processed tracks.
        detector_name: Name of the face detector model/algorithm.
        inference_ms: Measured face detection inference latency (ms).
        quality_ms: Measured face quality assessment latency (ms).
        total_ms: Total face processing wall-clock time (ms).
        tracks_processed: Number of person tracks evaluated.
        status: Status of the face analysis pass.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    frame_id: int = Field(ge=0)
    timestamp: datetime
    source_id: str = "default"
    observations: list[FaceObservation] = Field(default_factory=list)
    detector_name: str = ""
    inference_ms: float = Field(ge=0.0, default=0.0)
    quality_ms: float = Field(ge=0.0, default=0.0)
    total_ms: float = Field(ge=0.0, default=0.0)
    tracks_processed: int = 0
    status: FaceProcessingStatus = FaceProcessingStatus.FACE_DETECTED

    @model_validator(mode="before")
    @classmethod
    def _normalize_analysis_aliases(cls, data: Any) -> Any:
        if isinstance(data, dict):
            if "faces" in data:
                faces = data.pop("faces")
                if "observations" not in data:
                    obs = []
                    for f in faces:
                        if isinstance(f, FaceDetection):
                            obs.append(
                                FaceObservation(
                                    track_id=f.track_id,
                                    face_bbox=f.bbox,
                                    detection_confidence=f.confidence,
                                    landmarks=f.landmarks,
                                    frame_id=data.get("frame_id", 0),
                                    timestamp=data.get("timestamp"),
                                )
                            )
                        elif isinstance(f, FaceObservation):
                            obs.append(f)
                    data["observations"] = obs
            if "latency_ms" in data and "total_ms" not in data:
                data["total_ms"] = data.pop("latency_ms")
            elif "latency_ms" in data:
                data.pop("latency_ms")
            if "faces_detected" in data:
                data.pop("faces_detected")
        return data

    @property
    def faces(self) -> list[FaceDetection]:
        return [o.to_face_detection() for o in self.observations]

    @property
    def latency_ms(self) -> float:
        return self.total_ms if self.total_ms > 0.0 else self.inference_ms

    @property
    def faces_detected(self) -> int:
        """Count of successful face detections in this pass."""
        return sum(
            1
            for o in self.observations
            if o.processing_status == FaceProcessingStatus.FACE_DETECTED
        )

    @property
    def usable_faces_count(self) -> int:
        """Count of usable faces suitable for downstream tasks."""
        return sum(1 for o in self.observations if o.is_usable)

    @property
    def usable_observations(self) -> list[FaceObservation]:
        """Convenience accessor for usable observations only."""
        return [o for o in self.observations if o.is_usable]


# ---------------------------------------------------------------------------
# Liveness
# ---------------------------------------------------------------------------


class LivenessSignal(BaseModel):
    """A single liveness signal from one signal provider.

    Attributes:
        signal_name: Which signal provider produced this.
        score: Liveness score in [0, 1] (1 = definitely live).
        confidence: Provider's confidence in its own assessment.
        is_live: Provider's binary decision (None if uncertain).
        attack_type: Suspected attack type, if any.
        metadata: Additional provider-specific information.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    signal_name: SignalName
    score: float = Field(ge=0.0, le=1.0)
    confidence: float = Field(ge=0.0, le=1.0, default=0.5)
    is_live: Optional[bool] = None
    attack_type: AttackType = AttackType.NONE
    metadata: dict[str, Any] = Field(default_factory=dict)


class LivenessResult(BaseModel):
    """Aggregated liveness decision combining multiple signals.

    Attributes:
        state: Final liveness state.
        score: Aggregated liveness score in [0, 1].
        confidence: Overall confidence in the liveness decision.
        signals: Individual signal results that contributed.
        attack_type: Most likely attack type if spoof is suspected.
        attack_suspected: Whether an attack is suspected.
        reason: Human-readable explanation of the decision.
        model_name: Name of the aggregation model/strategy.
        model_version: Version of the aggregation model/strategy.
        track_id: Vision track this result belongs to.
        timestamp: When the decision was made.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    state: LivenessState
    decision: Optional[PadDecision] = None
    score: float = Field(ge=0.0, le=1.0)
    confidence: float = Field(ge=0.0, le=1.0, default=0.5)
    signals: list[LivenessSignal] = Field(default_factory=list)
    attack_type: AttackType = AttackType.NONE
    attack_suspected: bool = False
    reason: str = ""
    model_name: str = ""
    model_version: str = ""
    track_id: Optional[TrackId] = None
    timestamp: Optional[datetime] = None

    @property
    def is_live(self) -> bool:
        """Fail-closed boolean indicating whether liveness is positively confirmed."""
        if self.decision is not None:
            return self.decision == PadDecision.BONA_FIDE
        return self.state == LivenessState.LIVE


class DetectionSecurityStatus(BaseModel):
    """Per-detection security and liveness evaluation status.

    Binds track lineage, face presence, quality gating, and Phase 5 PAD outcome.
    Enforces the fundamental architectural boundary:
        DETECTED != LIVE
        TRACKED != LIVE
        FACE DETECTED != STUDENT
        LIVE != ATTENDANCE

    Attributes:
        source_id: Camera identifier this detection originated from.
        track_id: Ephemeral vision-system track identifier.
        frame_id: Originating frame sequence number.
        timestamp: Evaluation timestamp (UTC).
        person_detected: Whether a person body was detected for this track.
        face_detected: Whether an associated face was detected.
        face_quality_status: Categorical quality level (or unusable reason).
        pad_status: Presentation Attack Detection decision (Phase 5).
        live_score: Bona fide probability score in [0, 1].
        spoof_score: Spoof probability score in [0, 1].
        uncertainty_score: Uncertainty score in [0, 1].
        security_state: Primary security state machine outcome.
        reason: Human-readable explanation of security verdict.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    source_id: str = "default"
    track_id: TrackId
    frame_id: int = Field(ge=0, default=0)
    timestamp: Optional[datetime] = None

    person_detected: bool = True
    face_detected: bool = False
    face_quality_status: Optional[str] = None

    pad_status: Optional[PadDecision] = None
    live_score: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    spoof_score: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    uncertainty_score: Optional[float] = Field(default=None, ge=0.0, le=1.0)

    security_state: DetectionSecurityState = DetectionSecurityState.PAD_PENDING
    reason: str = ""

    @property
    def is_live(self) -> bool:
        """Strict fail-closed boolean. True ONLY if security_state == DetectionSecurityState.LIVE.

        Absence of a spoof result, missing PAD, error, or unverified state NEVER implies live.
        """
        return self.security_state == DetectionSecurityState.LIVE

    @property
    def is_attendance_eligible(self) -> bool:
        """Determines whether this detection is eligible to proceed downstream toward attendance.

        Strict fail-closed rule: ONLY positively verified LIVE faces are eligible.
        """
        return self.security_state == DetectionSecurityState.LIVE


# ---------------------------------------------------------------------------
# Recognition
# ---------------------------------------------------------------------------


class RecognitionCandidate(BaseModel):
    """A candidate match from the recognition gallery.

    Attributes:
        student_id: The enrolled student identifier.
        similarity: Cosine similarity score.
        rank: Rank among all candidates (1 = best match).
        student_name: Human-readable student display name.
        metadata: Additional metadata from enrollment.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    student_id: StudentId
    similarity: float = Field(ge=-1.0, le=1.0)
    rank: int = Field(ge=1)
    student_name: str = ""
    metadata: dict[str, Any] = Field(default_factory=dict)


class RecognitionResult(BaseModel):
    """Face recognition result for a single face observation.

    A recognition result does NOT imply liveness. Identity and liveness
    are independent — they are combined only in the EvidenceEngine.

    Attributes:
        student_id: Best-match student ID (None if no match or unknown).
        student_name: Best-match student name (None if no match).
        similarity: Top-1 similarity score.
        margin: Difference between top-1 and top-2 similarity.
        confidence: Overall recognition confidence.
        candidates: Ranked list of candidate matches.
        is_recognized: Whether recognition threshold was met.
        state: RecognitionState classification (IDENTIFIED, UNKNOWN, AMBIGUOUS, etc.).
        second_best_student_id: Top-2 candidate student ID if available.
        second_best_similarity: Top-2 candidate similarity score.
        attendance_eligible: Whether identity is verified and eligible for attendance.
        model_name: Underlying feature extraction model name.
        model_version: Underlying feature extraction model version.
        embedding: Optional L2-normalized 512-D embedding vector.
        track_id: Vision track this result belongs to.
        timestamp: When the recognition was performed.
        reason: Diagnostic reason explaining the decision.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    student_id: Optional[StudentId] = None
    student_name: Optional[str] = None
    similarity: float = Field(ge=-1.0, le=1.0, default=0.0)
    margin: float = Field(ge=0.0, default=0.0)
    confidence: float = Field(ge=0.0, le=1.0, default=0.0)
    candidates: list[RecognitionCandidate] = Field(default_factory=list)
    is_recognized: bool = False
    state: RecognitionState = RecognitionState.NOT_EVALUATED
    second_best_student_id: Optional[StudentId] = None
    second_best_similarity: float = Field(ge=-1.0, le=1.0, default=0.0)
    attendance_eligible: bool = False
    model_name: str = ""
    model_version: str = ""
    embedding: Optional[list[float]] = None
    track_id: Optional[TrackId] = None
    timestamp: Optional[datetime] = None
    reason: str = ""


# ---------------------------------------------------------------------------
# Evidence
# ---------------------------------------------------------------------------


class Evidence(BaseModel):
    """Combined evidence for an attendance decision.

    Merges identity, liveness, quality, and temporal information.
    The EvidenceEngine produces this; the AttendanceEngine consumes it.

    Attributes:
        track_id: Vision track being evaluated.
        student_id: Candidate student identity (None if unrecognized).
        identity_score: Recognition confidence.
        liveness_score: Aggregated liveness confidence.
        quality_score: Face quality score.
        track_stability: Track consistency score.
        observation_count: Number of observations contributing.
        temporal_consistency: Temporal identity consistency score.
        overall_score: Fused evidence score.
        is_sufficient: Whether evidence meets attendance threshold.
        reason: Human-readable explanation.
        timestamp: When the evidence was computed.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    track_id: TrackId
    student_id: Optional[StudentId] = None
    identity_score: float = Field(ge=0.0, le=1.0, default=0.0)
    liveness_score: float = Field(ge=0.0, le=1.0, default=0.0)
    quality_score: float = Field(ge=0.0, le=1.0, default=0.0)
    track_stability: float = Field(ge=0.0, le=1.0, default=0.0)
    observation_count: int = Field(ge=0, default=0)
    temporal_consistency: float = Field(ge=0.0, le=1.0, default=0.0)
    overall_score: float = Field(ge=0.0, le=1.0, default=0.0)
    is_sufficient: bool = False
    reason: str = ""
    timestamp: Optional[datetime] = None

    # Phase 8 extended fields (with backward-compatible defaults)
    source_id: str = "default"
    student_name: Optional[str] = None
    identity_state: IdentityEvidenceState = IdentityEvidenceState.UNKNOWN
    identity_similarity: float = Field(default=0.0, ge=0.0, le=1.0)
    identity_margin: float = Field(default=0.0, ge=0.0)
    identity_consistency: float = Field(default=0.0, ge=0.0, le=1.0)
    quality_state: FaceQualityLevel = FaceQualityLevel.ACCEPTABLE
    passive_pad_state: LivenessState = LivenessState.UNKNOWN
    passive_pad_score: float = Field(default=0.0, ge=0.0, le=1.0)
    temporal_pad_state: TemporalLivenessState = TemporalLivenessState.PENDING
    temporal_pad_score: float = Field(default=0.0, ge=0.0, le=1.0)
    track_state: TrackState = TrackState.CONFIRMED
    overall_state: EvidenceOverallState = EvidenceOverallState.INSUFFICIENT_EVIDENCE
    attendance_eligible: bool = False
    evidence_count: int = Field(default=0, ge=0)
    evidence_window_seconds: float = Field(default=0.0, ge=0.0)
    reason_codes: list[EvidenceReasonCode] = Field(default_factory=list)
    conflict_flags: list[str] = Field(default_factory=list)
    is_stale: bool = False
    processing_latency_ms: float = Field(default=0.0, ge=0.0)
    policy_version: str = "1.0.0"
    fusion_version: str = "1.0.0"


EvidenceFusionResult = Evidence
"""Alias: EvidenceFusionResult is the complete Phase 8 typed evidence contract."""


class AttendanceCandidate(BaseModel):
    """Security-gated candidate for future attendance consideration.

    Architectural enforcement: A detection or track can NEVER be directly marked
    for attendance. Attendance eligibility conceptually requires:
        identity_verified AND liveness_verified AND quality_acceptable AND evidence_sufficient
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    track_id: TrackId
    security_status: DetectionSecurityStatus
    identity_result: Optional[RecognitionResult] = None
    face_quality: Optional[FaceQualityResult | FaceQuality] = None
    liveness_result: Optional[LivenessResult] = None
    evidence_result: Optional[Evidence] = None

    @property
    def is_attendance_allowed(self) -> bool:
        """Strict fail-closed check for future attendance processing.

        A candidate is allowed ONLY when:
        1. Security status is LIVE (fail-closed)
        2. Identity is verified
        3. Quality is acceptable/usable
        4. Evidence is sufficient
        """
        if not self.security_status.is_attendance_eligible:
            return False
        if self.identity_result is None or not self.identity_result.is_recognized:
            return False
        if self.face_quality is None or not getattr(self.face_quality, "is_usable", False):
            return False
        if self.evidence_result is None or not self.evidence_result.is_sufficient:
            return False
        return True


# ---------------------------------------------------------------------------
# Attendance
# ---------------------------------------------------------------------------


class AttendanceEvent(BaseModel):
    """A single attendance decision event.

    Attributes:
        student_id: Student who was evaluated.
        status: Attendance decision.
        evidence: The evidence that led to this decision.
        track_id: Vision track that triggered this event.
        timestamp: When the decision was made.
        session_id: Attendance session identifier.
        student_name: Human-readable student display name.
        event_type: Specific attendance event trigger type.
        previous_state: State before this transition.
        new_state: State after this transition.
        reason_codes: Structured explainability codes.
        arrival_time: Timestamp when student was first verified/present.
        departure_time: Timestamp when student left the classroom.
        policy_version: Version of the active attendance policy.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    student_id: Optional[StudentId] = None
    status: AttendanceStatus
    evidence: Optional[Evidence] = None
    track_id: Optional[TrackId] = None
    timestamp: Optional[datetime] = None
    session_id: str = ""

    # Extended Phase 9 fields with backward-compatible defaults
    student_name: Optional[str] = None
    event_type: AttendanceEventType = AttendanceEventType.STUDENT_PRESENT
    previous_state: StudentAttendanceState = StudentAttendanceState.OBSERVED
    new_state: StudentAttendanceState = StudentAttendanceState.PRESENT
    reason_codes: list[AttendanceReasonCode] = Field(default_factory=list)
    arrival_time: Optional[datetime] = None
    departure_time: Optional[datetime] = None
    policy_version: str = "1.0.0"


class AttendanceRecord(BaseModel):
    """Canonical session attendance record for a single student.

    Invariant: ONE SESSION + ONE STUDENT = ONE ATTENDANCE RECORD.
    All track changes, re-identifications, and temporal observations for a student
    update this canonical record.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    session_id: str
    student_id: StudentId
    student_name: Optional[str] = None
    status: AttendanceStatus = AttendanceStatus.UNKNOWN
    state: StudentAttendanceState = StudentAttendanceState.OBSERVED
    first_verified_at: Optional[datetime] = None
    last_verified_at: Optional[datetime] = None
    arrival_time: Optional[datetime] = None
    departure_time: Optional[datetime] = None
    total_observed_duration: float = Field(ge=0.0, default=0.0)
    valid_observation_count: int = Field(ge=0, default=0)
    associated_track_ids: list[TrackId] = Field(default_factory=list)
    liveness_status: str = "unknown"
    confidence_score: float = Field(ge=0.0, le=1.0, default=0.0)
    reason_codes: list[str] = Field(default_factory=list)
    created_at: Optional[datetime] = None
    updated_at: Optional[datetime] = None


class AttendanceSessionSummary(BaseModel):
    """Finalized attendance report for an entire classroom session."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    session_id: str
    mode: str = "quick"
    session_state: AttendanceSessionState = AttendanceSessionState.FINALIZED
    started_at: datetime
    ended_at: Optional[datetime] = None
    total_duration_seconds: float = 0.0
    present_students: list[StudentId] = Field(default_factory=list)
    absent_students: list[StudentId] = Field(default_factory=list)
    left_students: list[StudentId] = Field(default_factory=list)
    unobserved_students: list[StudentId] = Field(default_factory=list)
    records: dict[str, AttendanceRecord] = Field(default_factory=dict)
    total_events: int = 0
    policy_version: str = "1.0.0"


# ---------------------------------------------------------------------------
# Monitoring
# ---------------------------------------------------------------------------


class PipelineMetrics(BaseModel):
    """Performance metrics snapshot for the processing pipeline.

    Attributes:
        capture_fps: Camera capture rate.
        processing_fps: Pipeline processing rate.
        display_fps: Display rendering rate.
        detection_latency_ms: Person detection latency.
        tracking_latency_ms: Tracker update latency.
        face_detection_latency_ms: Face detection latency.
        liveness_latency_ms: Liveness evaluation latency.
        recognition_latency_ms: Face recognition latency.
        active_tracks: Number of currently active tracks.
        frames_processed: Total frames processed.
        frames_dropped: Total frames dropped.
        timestamp: When these metrics were captured.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    capture_fps: float = 0.0
    processing_fps: float = 0.0
    display_fps: float = 0.0
    detection_latency_ms: float = 0.0
    tracking_latency_ms: float = 0.0
    face_detection_latency_ms: float = 0.0
    liveness_latency_ms: float = 0.0
    recognition_latency_ms: float = 0.0
    active_tracks: int = 0
    frames_processed: int = 0
    frames_dropped: int = 0
    timestamp: Optional[datetime] = None


class CameraStatus(BaseModel):
    """Current camera health status."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    is_connected: bool = False
    source_id: str = ""
    resolution: tuple[int, int] = (0, 0)
    fps: float = 0.0
    frames_captured: int = 0
    last_frame_timestamp: Optional[datetime] = None
    error_message: str = ""
    health_state: CameraHealthState = CameraHealthState.STOPPED
    uptime_seconds: float = 0.0
    frames_dropped: int = 0
    read_failures: int = 0
    reconnect_count: int = 0


# ---------------------------------------------------------------------------
# Phase 6: Temporal Liveness Contracts
# ---------------------------------------------------------------------------


class TemporalObservationEntry(BaseModel):
    """A single timestamped observation for a track stored in the temporal buffer."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    track_id: TrackId
    frame_id: int
    timestamp: datetime
    face_bbox: BoundingBox
    detection_confidence: float
    yaw: float = 0.0
    pitch: float = 0.0
    roll: float = 0.0
    quality_score: float = 0.0
    quality_usable: bool = False
    passive_pad_score: Optional[float] = None
    passive_pad_decision: Optional[PadDecision] = None
    passive_pad_confidence: Optional[float] = None
    landmarks_available: bool = False
    bbox_displacement_px: float = 0.0
    pose_delta_yaw: float = 0.0
    pose_delta_pitch: float = 0.0
    frame_interval_ms: float = 0.0


class TemporalLivenessObservation(BaseModel):
    """Per-track temporal liveness assessment emitted by Phase 6 Temporal Decision Engine."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    source_id: str = "default"
    track_id: TrackId
    frame_id: int
    timestamp: datetime
    window_start_timestamp: Optional[datetime] = None
    window_end_timestamp: Optional[datetime] = None

    state: TemporalLivenessState = TemporalLivenessState.PENDING
    temporal_live_score: float = 0.0       # [0, 1]
    temporal_spoof_score: float = 0.0      # [0, 1]
    temporal_uncertainty: float = 1.0      # [0, 1]

    window_duration_s: float = 0.0
    observation_count: int = 0
    effective_fps: float = 0.0
    track_stability: TrackStability = TrackStability.NEW

    # Feature summary
    bbox_motion_mean_px: float = 0.0
    bbox_motion_std_px: float = 0.0
    pose_variation_yaw: float = 0.0
    pose_variation_pitch: float = 0.0
    passive_pad_score_mean: float = 0.0
    passive_pad_score_std: float = 0.0
    passive_pad_consistent_live: bool = False
    passive_pad_consistent_spoof: bool = False

    provider_name: str = "temporal_decision_engine"
    model_name: str = "multi_signal_classical"
    model_version: str = "1.0.0"
    latency_ms: float = 0.0
    reason: str = ""
    reason_codes: list[str] = Field(default_factory=list)
    error: Optional[str] = None

