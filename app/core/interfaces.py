"""Abstract provider interfaces for all AI subsystems.

Each interface is an ABC that defines the contract a concrete provider must
fulfill. Providers are created by factories (see ``app.factory.registry``),
never instantiated directly by the pipeline.

Key design decisions:
- ``initialize()`` / ``shutdown()`` lifecycle for resource management.
- Every provider method uses strongly-typed contracts.
- ``CameraProvider`` is separate from AI providers — it runs in its own thread.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Optional

from app.core.contracts import (
    AttendanceEvent,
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
    TrackingResult,
)
from app.core.types import FaceProcessingStatus, FaceQualityLevel
import numpy as np


# ---------------------------------------------------------------------------
# Camera
# ---------------------------------------------------------------------------


class CameraProvider(ABC):
    """Abstract camera source.

    Implementations: WebcamProvider, IPCameraProvider, RTSPProvider, FileProvider.
    """

    @abstractmethod
    def initialize(self) -> None:
        """Open the camera and begin capturing."""

    @abstractmethod
    def read_frame(self) -> Optional[Frame]:
        """Return the latest frame, or None if unavailable."""

    @abstractmethod
    def get_status(self) -> CameraStatus:
        """Return current camera health status."""

    @abstractmethod
    def shutdown(self) -> None:
        """Release camera resources."""

    @property
    @abstractmethod
    def is_opened(self) -> bool:
        """Whether the camera is currently connected and capturing."""

    def reconnect(self) -> bool:
        """Attempt to reconnect to the camera.
        
        Default implementation returns False. Subclasses may override.
        """
        return False


# ---------------------------------------------------------------------------
# Detection
# ---------------------------------------------------------------------------


class PersonDetector(ABC):
    """Abstract person detector.

    Implementations: YoloPersonDetector (Phase 2).
    """

    @abstractmethod
    def initialize(self) -> None:
        """Load model and warm up."""

    @abstractmethod
    def detect(self, frame: Frame) -> list[PersonDetection]:
        """Detect persons in a frame.

        Args:
            frame: The input frame.

        Returns:
            List of person detections, possibly empty.
        """

    @abstractmethod
    def shutdown(self) -> None:
        """Release model resources."""

    @property
    @abstractmethod
    def model_name(self) -> str:
        """Name of the underlying model."""


# ---------------------------------------------------------------------------
# Tracking
# ---------------------------------------------------------------------------


class Tracker(ABC):
    """Abstract multi-object tracker.

    Implementations: ByteTrackTracker (Phase 3), BoTSortTracker (Phase 3).
    """

    @abstractmethod
    def initialize(self) -> None:
        """Initialize tracker state."""

    @abstractmethod
    def update(
        self,
        detections: list[PersonDetection],
        frame: Frame,
    ) -> list[PersonTrack]:
        """Update tracks with new detections.

        Args:
            detections: Person detections from the current frame.
            frame: The current frame (for optional appearance features or source info).

        Returns:
            Updated list of active PersonTrack objects.
        """

    @abstractmethod
    def reset(self) -> None:
        """Reset all tracks."""

    @abstractmethod
    def shutdown(self) -> None:
        """Release resources."""

    @property
    @abstractmethod
    def tracker_name(self) -> str:
        """Name of the tracker algorithm."""

    def get_active_tracks(self) -> list[PersonTrack]:
        """Return active tracks without performing a detection update pass."""
        return []


# ---------------------------------------------------------------------------
# Face Detection
# ---------------------------------------------------------------------------


class FaceDetector(ABC):
    """Abstract face detector.

    Implementations: ScrfdFaceDetector (Phase 4), YunetFaceDetector (Phase 4).
    """

    @abstractmethod
    def initialize(self) -> None:
        """Load model and warm up."""

    @abstractmethod
    def detect(
        self,
        frame: Frame,
        regions: Optional[list[Track] | list[PersonTrack]] = None,
    ) -> list[FaceDetection]:
        """Detect faces in a frame, optionally restricted to person regions.

        Args:
            frame: The input frame.
            regions: Optional list of tracked person regions to search within.

        Returns:
            List of face detections.
        """

    def detect_with_result(
        self,
        frame: Frame,
        regions: Optional[list[Track] | list[PersonTrack]] = None,
    ) -> FaceAnalysisResult:
        """Detect faces and return a full FaceAnalysisResult.

        Default implementation wraps `detect()`. Subclasses may override for efficiency.
        """
        detections = self.detect(frame, regions=regions)
        observations = [
            FaceObservation(
                track_id=getattr(d, "track_id", None),
                bbox=d.bbox,
                confidence=d.confidence,
                landmarks=d.landmarks,
                source_frame_id=frame.frame_id,
            )
            for d in detections
        ]
        return FaceAnalysisResult(
            frame_id=frame.frame_id,
            timestamp=frame.timestamp,
            faces=detections,
            observations=observations,
            status=FaceProcessingStatus.SUCCESS if detections else FaceProcessingStatus.NO_FACES,
        )

    @abstractmethod
    def shutdown(self) -> None:
        """Release model resources."""

    @property
    @abstractmethod
    def model_name(self) -> str:
        """Name of the underlying model."""


# ---------------------------------------------------------------------------
# Face Quality
# ---------------------------------------------------------------------------


class FaceQualityAnalyzer(ABC):
    """Abstract face quality assessor.

    Implementations: DefaultFaceQualityAnalyzer (Phase 4).
    """

    @abstractmethod
    def analyze(self, face: FaceDetection, frame: Frame) -> FaceQuality:
        """Assess the quality of a detected face.

        Args:
            face: The face detection to evaluate.
            frame: The source frame.

        Returns:
            Quality assessment (legacy FaceQuality contract).
        """

    def analyze_result(
        self,
        face: FaceDetection | FaceObservation,
        frame: Frame,
    ) -> FaceQualityResult:
        """Assess the quality and return a comprehensive FaceQualityResult.

        Default implementation adapts analyze() to FaceQualityResult. Subclasses override.
        """
        det = face.to_face_detection() if isinstance(face, FaceObservation) else face
        legacy = self.analyze(det, frame)
        return FaceQualityResult(
            overall_score=legacy.overall_score,
            level=FaceQualityLevel.from_score(legacy.overall_score),
            sharpness=legacy.sharpness,
            brightness=legacy.brightness,
            contrast=legacy.contrast,
            is_usable=legacy.is_usable,
        )


# ---------------------------------------------------------------------------
# Face Alignment
# ---------------------------------------------------------------------------


class FaceAligner(ABC):
    """Abstract face alignment interface for canonical 112x112 facial alignment.

    Used by downstream Recognition (Phase 6).
    """

    @abstractmethod
    def align(
        self,
        image: np.ndarray,
        landmarks: list[Landmark] | np.ndarray,
        output_size: tuple[int, int] = (112, 112),
    ) -> np.ndarray:
        """Align a face crop using 5-point facial landmarks to canonical orientation."""


# ---------------------------------------------------------------------------
# Liveness
# ---------------------------------------------------------------------------


class LivenessSignalProvider(ABC):
    """Abstract provider for a single liveness signal.

    Implementations: PassivePadSignal, MotionSignal, TextureSignal, etc.
    Each provider contributes one signal to the LivenessProvider aggregator.
    """

    @abstractmethod
    def initialize(self) -> None:
        """Load any required models."""

    @abstractmethod
    def evaluate(
        self,
        face: FaceDetection,
        frame: Frame,
        quality: FaceQuality,
        history: Optional[list[FaceDetection]] = None,
    ) -> LivenessSignal:
        """Produce a liveness signal for a detected face.

        Args:
            face: The face detection to evaluate.
            frame: The source frame.
            quality: Quality assessment of the face.
            history: Optional temporal history of face detections for this track.

        Returns:
            A single liveness signal.
        """

    @abstractmethod
    def shutdown(self) -> None:
        """Release resources."""

    @property
    @abstractmethod
    def signal_name(self) -> str:
        """Identifier for this signal provider."""


class LivenessProvider(ABC):
    """Abstract aggregated liveness provider.

    Orchestrates multiple ``LivenessSignalProvider`` instances and aggregates
    their signals into a single ``LivenessResult``.

    Implementations: CustomMultiSignalLivenessProvider (Phase 5-7),
                     CommercialLivenessProvider (future).
    """

    @abstractmethod
    def initialize(self) -> None:
        """Initialize all signal providers."""

    @abstractmethod
    def evaluate(
        self,
        face: FaceDetection,
        frame: Frame,
        quality: FaceQuality,
        history: Optional[list[FaceDetection]] = None,
    ) -> LivenessResult:
        """Evaluate liveness by aggregating multiple signals.

        Args:
            face: The face detection to evaluate.
            frame: The source frame.
            quality: Quality assessment of the face.
            history: Optional temporal history.

        Returns:
            Aggregated liveness result.
        """

    @abstractmethod
    def shutdown(self) -> None:
        """Release all signal provider resources."""


# ---------------------------------------------------------------------------
# Recognition
# ---------------------------------------------------------------------------


class RecognitionProvider(ABC):
    """Abstract face recognition provider.

    Implementations: ArcFaceRecognitionProvider (Phase 8).
    """

    @abstractmethod
    def initialize(self) -> None:
        """Load model and gallery."""

    @abstractmethod
    def recognize(
        self,
        face: FaceDetection,
        frame: Frame,
        quality: FaceQuality,
    ) -> RecognitionResult:
        """Recognize a face against the enrolled gallery.

        A recognition result does NOT imply liveness.

        Args:
            face: The face detection to recognize.
            frame: The source frame.
            quality: Quality assessment of the face.

        Returns:
            Recognition result with candidate matches.
        """

    @abstractmethod
    def shutdown(self) -> None:
        """Release model resources."""

    @property
    @abstractmethod
    def model_name(self) -> str:
        """Name of the underlying model."""


# ---------------------------------------------------------------------------
# Evidence Engine
# ---------------------------------------------------------------------------


class EvidenceEngine(ABC):
    """Abstract evidence fusion engine.

    Combines identity, liveness, quality, and temporal evidence into a
    unified ``Evidence`` object for attendance decisions.

    Implementations: TwoStageEvidenceFusionEngine (Phase 8), MockEvidenceEngine.
    """

    def initialize(self) -> None:
        """Initialize any models or resources needed for evidence fusion."""
        pass

    def shutdown(self) -> None:
        """Release resources on shutdown."""
        pass

    @abstractmethod
    def evaluate(
        self,
        track: Track | PersonTrack,
        recognition: Optional[RecognitionResult] = None,
        liveness: Optional[LivenessResult] = None,
        quality: Optional[FaceQuality | FaceQualityResult] = None,
        temporal: Optional[TemporalLivenessObservation] = None,
        frame: Optional[Frame] = None,
    ) -> Evidence:
        """Fuse multiple evidence sources into a unified Evidence result.

        Args:
            track: The current track (Track or PersonTrack).
            recognition: Recognition result (may be None if not yet run).
            liveness: Passive PAD liveness result (may be None if not yet run).
            quality: Face quality assessment (may be None if no face detected).
            temporal: Optional Phase 6 temporal liveness observation.
            frame: Optional originating video frame.

        Returns:
            Combined evidence (Evidence / EvidenceFusionResult).
        """


# ---------------------------------------------------------------------------
# Attendance Engine
# ---------------------------------------------------------------------------


class AttendanceEngine(ABC):
    """Abstract attendance decision engine.

    Implementations: QuickAttendanceEngine, ContinuousAttendanceEngine (Phase 10).
    """

    @abstractmethod
    def initialize(self) -> None:
        """Initialize attendance session."""

    @abstractmethod
    def process_evidence(self, evidence: Evidence) -> Optional[AttendanceEvent]:
        """Process evidence and potentially generate an attendance event.

        Args:
            evidence: Fused evidence from the evidence engine.

        Returns:
            An attendance event if a decision was made, else None.
        """

    @abstractmethod
    def get_session_results(self) -> list[AttendanceEvent]:
        """Return all attendance events for the current session."""

    @abstractmethod
    def shutdown(self) -> None:
        """End the attendance session."""

    def tick(self, timestamp: Optional[datetime] = None) -> list[AttendanceEvent]:
        """Periodic lifecycle tick to evaluate time-based state transitions.

        Handles grace period expiration for temporarily unobserved students,
        departure detection timeouts, and one-click observation window expiration.

        Args:
            timestamp: Optional current frame timestamp.

        Returns:
            List of generated attendance events, if any.
        """
        return []

    def start_session(self, session_id: Optional[str] = None, mode: Optional[Any] = None) -> str:
        """Explicitly start an attendance session."""
        return session_id or "default_session"

    def pause_session(self) -> None:
        """Pause the current attendance session."""
        pass

    def resume_session(self) -> None:
        """Resume the paused attendance session."""
        pass

    def finalize_session(self) -> Any:
        """Finalize the current attendance session."""
        return self.get_session_results()

    def reset(self) -> None:
        """Reset session state."""
        pass


# ---------------------------------------------------------------------------
# Visualization
# ---------------------------------------------------------------------------


class VisualizationProvider(ABC):
    """Abstract visualization / display provider.

    Implementations: OpenCVVisualizationProvider (Phase 1+).
    """

    @abstractmethod
    def render(
        self,
        frame: Frame,
        tracks: list[Track] | list[PersonTrack],
        faces: list[FaceDetection],
        metrics: Optional[PipelineMetrics] = None,
    ) -> None:
        """Render the annotated frame.

        Args:
            frame: The source frame.
            tracks: Active tracks to overlay.
            faces: Detected faces to overlay.
            metrics: Optional performance metrics to display.
        """

    @abstractmethod
    def shutdown(self) -> None:
        """Release display resources."""
