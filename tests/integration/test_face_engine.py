"""Integration tests for Phase 4 Face Detection & Quality Assessment Engine."""

from datetime import datetime, timezone
import numpy as np
import pytest

from app.camera.buffer import LatestFrameBuffer
from app.config.schema import AppConfig
from app.core.contracts import (
    BoundingBox,
    FaceAnalysisResult,
    Frame,
    PersonDetection,
    PersonTrack,
    TrackingResult,
)
from app.core.types import FaceQualityLevel, TrackState
from app.face.buffer import LatestFaceBuffer
from app.face.quality import DefaultFaceQualityAnalyzer
from app.face.scheduler import FaceProcessingScheduler
from app.face.worker import FaceWorker
from app.pipeline.pipeline import Pipeline
from app.tracking.buffer import LatestTrackingBuffer
from app.tracking.bytetrack import ByteTrackTracker
from mocks.providers import (
    MockAttendanceEngine,
    MockCameraProvider,
    MockEvidenceEngine,
    MockFaceDetector,
    MockFaceQualityAnalyzer,
    MockLivenessProvider,
    MockPersonDetector,
    MockRecognitionProvider,
    MockTracker,
    MockVisualizationProvider,
)


def test_full_pipeline_with_face_subsystem():
    """Verify that full pipeline processes frames and populates faces and qualities."""
    config = AppConfig()
    pipeline = Pipeline(
        config=config,
        camera=MockCameraProvider(),
        detector=MockPersonDetector(num_detections=2),
        tracker=MockTracker(),
        face_detector=MockFaceDetector(),
        face_quality=DefaultFaceQualityAnalyzer(),
        liveness=MockLivenessProvider(),
        recognition=MockRecognitionProvider(),
        evidence_engine=MockEvidenceEngine(),
        attendance_engine=MockAttendanceEngine(),
        visualization=MockVisualizationProvider(),
    )

    pipeline.initialize()

    # Create synthetic frame
    img = np.ones((480, 640, 3), dtype=np.uint8) * 128
    frame = Frame(
        image=img,
        sequence_number=1,
        timestamp=datetime.now(timezone.utc),
        source_id="mock_camera",
    )

    result = pipeline.process_frame(frame)

    assert len(result.detections) == 2
    assert len(result.tracks) == 2
    assert len(result.faces) == 2
    assert len(result.qualities) == 2

    # Check track correlation: faces should carry track IDs
    track_ids = {t.track_id for t in result.tracks}
    for f in result.faces:
        assert f.track_id in track_ids

    pipeline.shutdown()


def test_face_worker_with_tracker_stream():
    """Verify async pipeline integration: Tracker -> FaceWorker -> LatestFaceBuffer."""
    detector = MockFaceDetector()
    detector.initialize()
    quality = DefaultFaceQualityAnalyzer()

    tracking_buf = LatestTrackingBuffer()
    frame_buf = LatestFrameBuffer()
    face_buf = LatestFaceBuffer()
    scheduler = FaceProcessingScheduler()

    worker = FaceWorker(
        face_detector=detector,
        quality_analyzer=quality,
        face_buffer=face_buf,
        scheduler=scheduler,
    )
    worker.start(tracking_buffer=tracking_buf, frame_buffer=frame_buf)

    try:
        # Stream 5 frames
        for frame_idx in range(1, 6):
            img = np.ones((480, 640, 3), dtype=np.uint8) * 128
            frame = Frame(
                image=img,
                sequence_number=frame_idx,
                timestamp=datetime.now(timezone.utc),
            )
            frame_buf.put(frame)

            t1 = PersonTrack(
                track_id=101,
                bbox=BoundingBox(x1=50, y1=50, x2=150, y2=300),
                track_state=TrackState.CONFIRMED,
            )
            tracking_buf.put(
                TrackingResult(
                    frame_id=frame_idx,
                    timestamp=frame.timestamp,
                    tracks=[t1],
                )
            )

            # Retrieve from face buffer
            face_res = face_buf.get(timeout=1.0, wait_for_new=True)
            if face_res is not None:
                assert face_res.frame_id == frame_idx
                assert len(face_res.observations) >= 1

        # Cache should have gathered observations for track 101
        cached = scheduler.cache.get_best(101, top_k=5, usable_only=False)
        assert len(cached) >= 1

    finally:
        worker.stop(timeout=1.0)
        detector.shutdown()
