"""Mock provider implementations for testing and Phase 0 validation.

Every mock implements the corresponding abstract interface and returns
plausible synthetic data. Mocks NEVER perform real AI inference.
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Optional

import numpy as np

from app.core.contracts import (
    AttendanceEvent,
    BoundingBox,
    CameraStatus,
    Evidence,
    FaceAnalysisResult,
    FaceDetection,
    FaceObservation,
    FaceQuality,
    FaceQualityResult,
    Frame,
    Landmark,
    LivenessResult,
    LivenessSignal,
    PersonDetection,
    PersonTrack,
    PipelineMetrics,
    RecognitionResult,
    TemporalLivenessObservation,
    Track,
)
from app.core.interfaces import (
    AttendanceEngine,
    CameraProvider,
    EvidenceEngine,
    FaceDetector,
    FaceQualityAnalyzer,
    LivenessProvider,
    LivenessSignalProvider,
    PersonDetector,
    RecognitionProvider,
    Tracker,
    VisualizationProvider,
)
from app.core.types import (
    AttendanceStatus,
    AttackType,
    BlurState,
    ExposureState,
    FaceProcessingStatus,
    FaceQualityLevel,
    LivenessState,
    ObservationType,
    PadDecision,
    PersonState,
    PoseState,
    SignalName,
    TrackId,
    TrackState,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Camera
# ---------------------------------------------------------------------------


class MockCameraProvider(CameraProvider):
    """Mock camera that produces synthetic frames."""

    def __init__(self, resolution: tuple[int, int] = (640, 480)) -> None:
        self._resolution = resolution
        self._is_opened = False
        self._frame_count = 0

    def initialize(self) -> None:
        self._is_opened = True
        self._frame_count = 0
        logger.info("MockCameraProvider initialized (resolution=%s)", self._resolution)

    def read_frame(self) -> Optional[Frame]:
        if not self._is_opened:
            return None
        self._frame_count += 1
        # Generate a synthetic image (black frame with some noise)
        h, w = self._resolution[1], self._resolution[0]
        image = np.zeros((h, w, 3), dtype=np.uint8)
        return Frame(
            image=image,
            timestamp=datetime.now(timezone.utc),
            sequence_number=self._frame_count,
            source_id="mock_camera",
        )

    def get_status(self) -> CameraStatus:
        return CameraStatus(
            is_connected=self._is_opened,
            source_id="mock_camera",
            resolution=self._resolution,
            fps=30.0,
            frames_captured=self._frame_count,
            last_frame_timestamp=datetime.now(timezone.utc) if self._is_opened else None,
        )

    def shutdown(self) -> None:
        self._is_opened = False
        logger.info("MockCameraProvider shut down")

    @property
    def is_opened(self) -> bool:
        return self._is_opened


# ---------------------------------------------------------------------------
# Detection
# ---------------------------------------------------------------------------


class MockPersonDetector(PersonDetector):
    """Mock detector that returns synthetic person detections."""

    def __init__(self, num_detections: int = 2) -> None:
        self._num_detections = num_detections
        self._initialized = False

    def initialize(self) -> None:
        self._initialized = True
        logger.info("MockPersonDetector initialized")

    def detect(self, frame: Frame) -> list[PersonDetection]:
        if not self._initialized:
            return []
        detections = []
        for i in range(self._num_detections):
            x_offset = 100 + i * 200
            detections.append(
                PersonDetection(
                    bbox=BoundingBox(
                        x1=float(x_offset),
                        y1=50.0,
                        x2=float(x_offset + 150),
                        y2=400.0,
                    ),
                    confidence=0.85 + i * 0.05,
                    class_id=0,
                )
            )
        return detections

    def shutdown(self) -> None:
        self._initialized = False
        logger.info("MockPersonDetector shut down")

    @property
    def model_name(self) -> str:
        return "mock_detector"


# ---------------------------------------------------------------------------
# Tracking
# ---------------------------------------------------------------------------


class MockTracker(Tracker):
    """Mock tracker that assigns sequential track IDs."""

    def __init__(self) -> None:
        self._next_id = 1
        self._initialized = False
        self._tracks: list[PersonTrack] = []

    def initialize(self) -> None:
        self._initialized = True
        self._next_id = 1
        self._tracks = []
        logger.info("MockTracker initialized")

    def update(
        self,
        detections: list[PersonDetection],
        frame: Frame,
    ) -> list[PersonTrack]:
        tracks = []
        for det in detections:
            tracks.append(
                PersonTrack(
                    track_id=TrackId(self._next_id),
                    source_id=frame.source_id,
                    bbox=det.bbox,
                    confidence=det.confidence,
                    track_state=TrackState.CONFIRMED,
                    observation_type=ObservationType.DETECTED,
                    age=1,
                    hits=1,
                    consecutive_hits=1,
                    consecutive_misses=0,
                    time_since_update=0,
                    state=PersonState.TRACKING,
                    first_seen_timestamp=frame.timestamp,
                    last_seen_timestamp=frame.timestamp,
                )
            )
            self._next_id += 1
        self._tracks = tracks
        return tracks

    def reset(self) -> None:
        self._next_id = 1
        self._tracks = []

    def shutdown(self) -> None:
        self._initialized = False
        self._tracks = []
        logger.info("MockTracker shut down")

    @property
    def tracker_name(self) -> str:
        return "mock_tracker"

    def get_active_tracks(self) -> list[PersonTrack]:
        return list(self._tracks)


# ---------------------------------------------------------------------------
# Face Detection
# ---------------------------------------------------------------------------


class MockFaceDetector(FaceDetector):
    """Mock face detector that returns one face per tracked person."""

    def __init__(self) -> None:
        self._initialized = False

    def initialize(self) -> None:
        self._initialized = True
        logger.info("MockFaceDetector initialized")

    def detect(
        self,
        frame: Frame,
        regions: Optional[list[Track] | list[PersonTrack]] = None,
    ) -> list[FaceDetection]:
        if not self._initialized or not regions:
            return []
        faces = []
        for track in regions:
            # Place face in upper portion of person bbox
            cx, cy = track.bbox.center
            fw = track.bbox.width * 0.4
            fh = track.bbox.height * 0.25
            faces.append(
                FaceDetection(
                    bbox=BoundingBox(
                        x1=cx - fw / 2,
                        y1=track.bbox.y1 + 10,
                        x2=cx + fw / 2,
                        y2=track.bbox.y1 + 10 + fh,
                    ),
                    confidence=0.92,
                    landmarks=[
                        Landmark(x=cx - 15, y=cy - 30, name="left_eye"),
                        Landmark(x=cx + 15, y=cy - 30, name="right_eye"),
                        Landmark(x=cx, y=cy - 10, name="nose"),
                        Landmark(x=cx - 10, y=cy + 10, name="left_mouth"),
                        Landmark(x=cx + 10, y=cy + 10, name="right_mouth"),
                    ],
                    track_id=track.track_id,
                )
            )
        return faces

    def shutdown(self) -> None:
        self._initialized = False
        logger.info("MockFaceDetector shut down")

    @property
    def model_name(self) -> str:
        return "mock_face_detector"


# ---------------------------------------------------------------------------
# Face Quality
# ---------------------------------------------------------------------------


class MockFaceQualityAnalyzer(FaceQualityAnalyzer):
    """Mock quality analyzer that returns usable quality for all faces."""

    def analyze(self, face: FaceDetection, frame: Frame) -> FaceQuality:
        return FaceQuality(
            score=0.85,
            level=FaceQualityLevel.HIGH,
            sharpness=0.9,
            brightness=0.6,
            yaw=2.0,
            pitch=1.0,
            roll=0.0,
            face_size=face.bbox.area,
            occlusion_score=0.0,
            is_usable=True,
        )

    def analyze_result(
        self,
        face: FaceDetection | FaceObservation,
        frame: Frame,
    ) -> FaceQualityResult:
        det = face.to_face_detection() if isinstance(face, FaceObservation) else face
        return FaceQualityResult(
            score=0.85,
            level=FaceQualityLevel.GOOD,
            sharpness=120.0,
            blur_state=BlurState.GOOD,
            brightness=128.0,
            exposure_state=ExposureState.ACCEPTABLE,
            yaw=2.0,
            pitch=1.0,
            roll=0.0,
            pose_state=PoseState.FRONTAL,
            face_size=det.bbox.area,
            occlusion_score=0.0,
            landmarks_valid=True,
            is_usable=True,
            ready_for_liveness=True,
            ready_for_recognition=True,
            flags=[],
        )


# ---------------------------------------------------------------------------
# Liveness
# ---------------------------------------------------------------------------


class MockLivenessSignalProvider(LivenessSignalProvider):
    """Mock liveness signal that always returns live."""

    def __init__(self, name: SignalName = SignalName.PASSIVE_PAD) -> None:
        self._name = name

    def initialize(self) -> None:
        logger.info("MockLivenessSignalProvider(%s) initialized", self._name.value)

    def evaluate(
        self,
        face: FaceDetection,
        frame: Frame,
        quality: FaceQuality,
        history: Optional[list[FaceDetection]] = None,
    ) -> LivenessSignal:
        return LivenessSignal(
            signal_name=self._name,
            score=0.9,
            confidence=0.85,
            is_live=True,
            attack_type=AttackType.NONE,
        )

    def shutdown(self) -> None:
        logger.info("MockLivenessSignalProvider(%s) shut down", self._name.value)

    @property
    def signal_name(self) -> str:
        return self._name.value


class MockLivenessProvider(LivenessProvider):
    """Mock aggregated liveness provider."""

    def initialize(self) -> None:
        logger.info("MockLivenessProvider initialized")

    def evaluate(
        self,
        face: FaceDetection,
        frame: Frame,
        quality: FaceQuality,
        history: Optional[list[FaceDetection]] = None,
    ) -> LivenessResult:
        is_usable = getattr(quality, "is_usable", True)
        decision = PadDecision.BONA_FIDE if is_usable else PadDecision.INSUFFICIENT_QUALITY
        state = LivenessState.LIVE if is_usable else LivenessState.UNCERTAIN
        score = 0.88 if is_usable else 0.0
        return LivenessResult(
            state=state,
            decision=decision,
            score=score,
            confidence=0.85,
            signals=[
                LivenessSignal(
                    signal_name=SignalName.PASSIVE_PAD,
                    score=0.9 if is_usable else 0.0,
                    confidence=0.85,
                    is_live=is_usable,
                ),
            ] if is_usable else [],
            attack_type=AttackType.NONE,
            attack_suspected=False,
            reason="Mock: all signals passed" if is_usable else "Mock: Face quality insufficient",
            model_name="mock_liveness",
            model_version="0.1.0",
            track_id=face.track_id,
            timestamp=datetime.now(timezone.utc),
        )

    def shutdown(self) -> None:
        logger.info("MockLivenessProvider shut down")


# ---------------------------------------------------------------------------
# Recognition
# ---------------------------------------------------------------------------


class MockRecognitionProvider(RecognitionProvider):
    """Mock recognition that always returns 'unknown'."""

    def initialize(self) -> None:
        logger.info("MockRecognitionProvider initialized")

    def recognize(
        self,
        face: FaceDetection,
        frame: Frame,
        quality: FaceQuality,
        liveness: Optional[Any] = None,
        temporal_obs: Optional[Any] = None,
        **kwargs: Any,
    ) -> RecognitionResult:
        return RecognitionResult(
            student_id=None,
            similarity=0.0,
            margin=0.0,
            confidence=0.0,
            candidates=[],
            is_recognized=False,
            track_id=face.track_id,
            timestamp=datetime.now(timezone.utc),
        )

    def shutdown(self) -> None:
        logger.info("MockRecognitionProvider shut down")

    @property
    def model_name(self) -> str:
        return "mock_recognition"


# ---------------------------------------------------------------------------
# Evidence
# ---------------------------------------------------------------------------


class MockEvidenceEngine(EvidenceEngine):
    """Mock evidence engine that returns insufficient evidence."""

    def evaluate(
        self,
        track: Track,
        recognition: Optional[RecognitionResult] = None,
        liveness: Optional[LivenessResult] = None,
        quality: Optional[FaceQuality] = None,
        temporal: Optional[TemporalLivenessObservation] = None,
        frame: Optional[Frame] = None,
    ) -> Evidence:
        return Evidence(
            track_id=track.track_id,
            student_id=recognition.student_id if recognition else None,
            identity_score=recognition.confidence if recognition else 0.0,
            liveness_score=liveness.score if liveness else 0.0,
            quality_score=quality.score if quality else 0.0,
            track_stability=0.5,
            observation_count=1,
            temporal_consistency=0.5,
            overall_score=0.3,
            is_sufficient=False,
            reason="Mock: insufficient observations",
            timestamp=datetime.now(timezone.utc),
        )


# ---------------------------------------------------------------------------
# Attendance
# ---------------------------------------------------------------------------


class MockAttendanceEngine(AttendanceEngine):
    """Mock attendance engine that collects events."""

    def __init__(self) -> None:
        self._events: list[AttendanceEvent] = []

    def initialize(self) -> None:
        self._events = []
        logger.info("MockAttendanceEngine initialized")

    def process_evidence(self, evidence: Evidence) -> Optional[AttendanceEvent]:
        # Mock: only mark present if evidence is sufficient
        if evidence.is_sufficient:
            event = AttendanceEvent(
                student_id=evidence.student_id,
                status=AttendanceStatus.PRESENT,
                evidence=evidence,
                track_id=evidence.track_id,
                timestamp=datetime.now(timezone.utc),
                session_id="mock_session",
            )
            self._events.append(event)
            return event
        return None

    def get_session_results(self) -> list[AttendanceEvent]:
        return list(self._events)

    def shutdown(self) -> None:
        logger.info("MockAttendanceEngine shut down (events=%d)", len(self._events))


# ---------------------------------------------------------------------------
# Visualization
# ---------------------------------------------------------------------------


class MockVisualizationProvider(VisualizationProvider):
    """Mock visualization that logs instead of displaying."""

    def render(
        self,
        frame: Frame,
        tracks: list[Track],
        faces: list[FaceDetection],
        metrics: Optional[PipelineMetrics] = None,
    ) -> None:
        logger.debug(
            "Mock render: frame=%d, tracks=%d, faces=%d",
            frame.sequence_number,
            len(tracks),
            len(faces),
        )

    def shutdown(self) -> None:
        logger.info("MockVisualizationProvider shut down")
