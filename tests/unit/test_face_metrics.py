"""Unit tests for FaceMetrics and FaceMetricsTracker."""

from datetime import datetime, timezone
import pytest

from app.core.contracts import BoundingBox, FaceAnalysisResult, FaceObservation, FaceQualityResult
from app.core.types import BlurState, ExposureState, FaceQualityLevel, PoseState
from app.face.metrics import FaceMetricsTracker


def test_face_metrics_tracker():
    tracker = FaceMetricsTracker()
    now = datetime.now(timezone.utc)
    bbox = BoundingBox(x1=10, y1=10, x2=100, y2=100)

    q1 = FaceQualityResult(
        score=0.88,
        level=FaceQualityLevel.EXCELLENT,
        blur_state=BlurState.GOOD,
        exposure_state=ExposureState.ACCEPTABLE,
        pose_state=PoseState.FRONTAL,
        is_usable=True,
    )
    q2 = FaceQualityResult(
        score=0.20,
        level=FaceQualityLevel.UNUSABLE,
        blur_state=BlurState.SEVERE_BLUR,
        exposure_state=ExposureState.UNDEREXPOSED,
        pose_state=PoseState.PROFILE,
        is_usable=False,
    )

    obs1 = FaceObservation(track_id=1, bbox=bbox, quality=q1, timestamp=now)
    obs2 = FaceObservation(track_id=2, bbox=bbox, quality=q2, timestamp=now)

    res = FaceAnalysisResult(
        frame_id=1,
        timestamp=now,
        observations=[obs1, obs2],
    )

    tracker.record_analysis(res, [q1, q2], det_latency_ms=10.0, qual_latency_ms=2.0)
    snap = tracker.get_snapshot()

    assert snap.total_frames_processed == 1
    assert snap.total_faces_detected == 2
    assert snap.total_usable_faces == 1
    assert snap.total_unusable_faces == 1
    assert snap.usability_rate == 0.5
    assert snap.avg_detection_latency_ms == 10.0
    assert snap.avg_quality_latency_ms == 2.0
    assert snap.avg_total_latency_ms == 12.0
    assert snap.quality_levels[FaceQualityLevel.EXCELLENT.value] == 1
    assert snap.quality_levels[FaceQualityLevel.UNUSABLE.value] == 1

    tracker.reset()
    snap2 = tracker.get_snapshot()
    assert snap2.total_frames_processed == 0
