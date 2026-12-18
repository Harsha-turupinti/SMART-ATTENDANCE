"""Integration tests for Phase 7 Face Recognition in the end-to-end Pipeline."""

from __future__ import annotations

import numpy as np
import pytest

from app.config.manager import ConfigManager
from app.config.schema import RecognitionConfig
from app.core.contracts import BoundingBox, FaceDetection, Frame, Landmark
from app.core.types import RecognitionState, StudentId, TrackId
from app.monitoring.metrics import MetricsCollector
from app.pipeline.pipeline import Pipeline
from app.recognition.arcface_provider import ArcFaceRecognitionProvider
from mocks.providers import (
    MockAttendanceEngine,
    MockCameraProvider,
    MockEvidenceEngine,
    MockFaceDetector,
    MockFaceQualityAnalyzer,
    MockLivenessProvider,
    MockPersonDetector,
    MockTracker,
    MockVisualizationProvider,
)


class ControllableFaceDetector(MockFaceDetector):
    """Face detector producing a face at consistent coordinates with track ID."""

    def __init__(self, track_id: int = 1) -> None:
        super().__init__()
        self.track_id = track_id

    def detect(self, frame, regions=None):
        cx, cy = 160.0, 160.0
        return [
            FaceDetection(
                bbox=BoundingBox(x1=cx - 40, y1=cy - 40, x2=cx + 40, y2=cy + 40),
                confidence=0.95,
                landmarks=[
                    Landmark(x=cx - 15, y=cy - 15, name="left_eye"),
                    Landmark(x=cx + 15, y=cy - 15, name="right_eye"),
                    Landmark(x=cx, y=cy, name="nose"),
                    Landmark(x=cx - 12, y=cy + 20, name="left_mouth"),
                    Landmark(x=cx + 12, y=cy + 20, name="right_mouth"),
                ],
                track_id=TrackId(self.track_id),
            )
        ]


class ConstantTracker(MockTracker):
    """Tracker that maintains a stable track ID=1 across frames."""

    def update(self, detections, frame):
        self._next_id = 1
        return super().update(detections, frame)


class TestRecognitionPipeline:
    def test_pipeline_with_arcface_recognition(self) -> None:
        config = ConfigManager.load()
        metrics = MetricsCollector()

        rec_cfg = RecognitionConfig(
            provider="arcface",
            model="buffalo_sc",
            similarity_threshold=0.40,
            temporal_confirmation_count=2,
            require_liveness=False,
        )
        rec_provider = ArcFaceRecognitionProvider(config=rec_cfg)

        face_detector = ControllableFaceDetector(track_id=1)

        pipeline = Pipeline(
            config=config,
            camera=MockCameraProvider(),
            detector=MockPersonDetector(num_detections=1),
            tracker=ConstantTracker(),
            face_detector=face_detector,
            face_quality=MockFaceQualityAnalyzer(),
            liveness=MockLivenessProvider(),
            recognition=rec_provider,
            evidence_engine=MockEvidenceEngine(),
            attendance_engine=MockAttendanceEngine(),
            visualization=MockVisualizationProvider(),
            metrics=metrics,
        )

        pipeline.initialize()
        try:
            # Cycle 1: Unknown
            res1 = pipeline.run_cycle()
            assert res1 is not None
            assert len(res1.recognition_results) == 1
            assert res1.recognition_results[0].state == RecognitionState.UNKNOWN

            # Enroll student using the detected face
            crop = rec_provider._extract_aligned_crop(res1.frame.image, res1.faces[0])
            emb = rec_provider.extract_embedding(crop)
            rec_provider.enroll_student(StudentId("STU_BOB"), "Bob Dylan", [emb])

            # Cycle 2: First match -> CANDIDATE
            res2 = pipeline.run_cycle()
            assert len(res2.recognition_results) == 1
            assert res2.recognition_results[0].state == RecognitionState.CANDIDATE
            assert res2.recognition_results[0].student_id == StudentId("STU_BOB")

            # Cycle 3: Second match -> IDENTIFIED (count=2 met)
            res3 = pipeline.run_cycle()
            assert len(res3.recognition_results) == 1
            assert res3.recognition_results[0].state == RecognitionState.IDENTIFIED
            assert res3.recognition_results[0].student_id == StudentId("STU_BOB")
            assert res3.recognition_results[0].is_recognized is True

        finally:
            pipeline.shutdown()
