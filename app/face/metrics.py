"""Real-time performance and quality metrics for the face subsystem."""

from __future__ import annotations

import threading
from dataclasses import dataclass, field

from app.core.contracts import FaceAnalysisResult, FaceQualityResult
from app.core.types import BlurState, ExposureState, FaceQualityLevel, PoseState


@dataclass
class FaceMetrics:
    """Snapshot of face detection and quality analysis metrics."""

    total_frames_processed: int = 0
    total_faces_detected: int = 0
    total_usable_faces: int = 0
    total_unusable_faces: int = 0
    usability_rate: float = 0.0

    avg_detection_latency_ms: float = 0.0
    avg_quality_latency_ms: float = 0.0
    avg_total_latency_ms: float = 0.0

    # Distributions
    quality_levels: dict[str, int] = field(
        default_factory=lambda: {lvl.value: 0 for lvl in FaceQualityLevel}
    )
    blur_states: dict[str, int] = field(
        default_factory=lambda: {s.value: 0 for s in BlurState}
    )
    exposure_states: dict[str, int] = field(
        default_factory=lambda: {s.value: 0 for s in ExposureState}
    )
    pose_states: dict[str, int] = field(
        default_factory=lambda: {s.value: 0 for s in PoseState}
    )


class FaceMetricsTracker:
    """Thread-safe accumulator for face detection and quality metrics."""

    def __init__(self, ema_alpha: float = 0.1) -> None:
        self._lock = threading.Lock()
        self._alpha = ema_alpha

        self._frames_processed: int = 0
        self._faces_detected: int = 0
        self._usable_faces: int = 0
        self._unusable_faces: int = 0

        self._det_latency_ema: float = 0.0
        self._qual_latency_ema: float = 0.0
        self._total_latency_ema: float = 0.0

        self._quality_counts: dict[str, int] = {lvl.value: 0 for lvl in FaceQualityLevel}
        self._blur_counts: dict[str, int] = {s.value: 0 for s in BlurState}
        self._exposure_counts: dict[str, int] = {s.value: 0 for s in ExposureState}
        self._pose_counts: dict[str, int] = {s.value: 0 for s in PoseState}

    def record_analysis(
        self,
        result: FaceAnalysisResult,
        qualities: list[FaceQualityResult],
        det_latency_ms: float,
        qual_latency_ms: float,
    ) -> None:
        """Record the outcome of a single face analysis pass."""
        with self._lock:
            self._frames_processed += 1
            num_faces = len(result.observations)
            self._faces_detected += num_faces

            for q in qualities:
                if q.is_usable:
                    self._usable_faces += 1
                else:
                    self._unusable_faces += 1

                self._quality_counts[q.level.value] = self._quality_counts.get(q.level.value, 0) + 1
                self._blur_counts[q.blur_state.value] = self._blur_counts.get(q.blur_state.value, 0) + 1
                self._exposure_counts[q.exposure_state.value] = (
                    self._exposure_counts.get(q.exposure_state.value, 0) + 1
                )
                self._pose_counts[q.pose_state.value] = self._pose_counts.get(q.pose_state.value, 0) + 1

            # Update latency EMAs
            total_lat = det_latency_ms + qual_latency_ms
            if self._frames_processed == 1:
                self._det_latency_ema = det_latency_ms
                self._qual_latency_ema = qual_latency_ms
                self._total_latency_ema = total_lat
            else:
                a = self._alpha
                self._det_latency_ema = a * det_latency_ms + (1.0 - a) * self._det_latency_ema
                self._qual_latency_ema = a * qual_latency_ms + (1.0 - a) * self._qual_latency_ema
                self._total_latency_ema = a * total_lat + (1.0 - a) * self._total_latency_ema

    def get_snapshot(self) -> FaceMetrics:
        """Retrieve a thread-safe snapshot of accumulated metrics."""
        with self._lock:
            total_eval = self._usable_faces + self._unusable_faces
            rate = (self._usable_faces / total_eval) if total_eval > 0 else 0.0

            return FaceMetrics(
                total_frames_processed=self._frames_processed,
                total_faces_detected=self._faces_detected,
                total_usable_faces=self._usable_faces,
                total_unusable_faces=self._unusable_faces,
                usability_rate=round(rate, 4),
                avg_detection_latency_ms=round(self._det_latency_ema, 2),
                avg_quality_latency_ms=round(self._qual_latency_ema, 2),
                avg_total_latency_ms=round(self._total_latency_ema, 2),
                quality_levels=dict(self._quality_counts),
                blur_states=dict(self._blur_counts),
                exposure_states=dict(self._exposure_counts),
                pose_states=dict(self._pose_counts),
            )

    def reset(self) -> None:
        """Reset all metrics."""
        with self._lock:
            self._frames_processed = 0
            self._faces_detected = 0
            self._usable_faces = 0
            self._unusable_faces = 0
            self._det_latency_ema = 0.0
            self._qual_latency_ema = 0.0
            self._total_latency_ema = 0.0
            for k in self._quality_counts:
                self._quality_counts[k] = 0
            for k in self._blur_counts:
                self._blur_counts[k] = 0
            for k in self._exposure_counts:
                self._exposure_counts[k] = 0
            for k in self._pose_counts:
                self._pose_counts[k] = 0
