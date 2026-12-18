"""Shared test fixtures."""

from __future__ import annotations

import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pytest

# Ensure project root is importable
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from app.config.manager import ConfigManager
from app.config.schema import AppConfig
from app.core.contracts import (
    BoundingBox,
    FaceDetection,
    FaceQuality,
    Frame,
    Landmark,
    PersonDetection,
    Track,
)
from app.core.types import FaceQualityLevel, PersonState, TrackId
from app.monitoring.metrics import MetricsCollector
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


@pytest.fixture
def sample_config() -> AppConfig:
    """Load default configuration for testing."""
    return ConfigManager.load(environment="development")


@pytest.fixture
def default_config() -> AppConfig:
    """Load just the default configuration."""
    return ConfigManager.load()


@pytest.fixture
def sample_frame() -> Frame:
    """Create a synthetic test frame."""
    return Frame(
        image=np.zeros((480, 640, 3), dtype=np.uint8),
        timestamp=datetime.now(timezone.utc),
        sequence_number=1,
        source_id="test",
    )


@pytest.fixture
def sample_bbox() -> BoundingBox:
    """Create a sample bounding box."""
    return BoundingBox(x1=100.0, y1=50.0, x2=250.0, y2=400.0)


@pytest.fixture
def sample_detection(sample_bbox: BoundingBox) -> PersonDetection:
    """Create a sample person detection."""
    return PersonDetection(bbox=sample_bbox, confidence=0.9)


@pytest.fixture
def sample_track(sample_bbox: BoundingBox) -> Track:
    """Create a sample track."""
    return Track(
        track_id=TrackId(1),
        bbox=sample_bbox,
        confidence=0.9,
        age=5,
        hits=5,
        time_since_update=0,
        state=PersonState.TRACKING,
    )


@pytest.fixture
def sample_face(sample_bbox: BoundingBox) -> FaceDetection:
    """Create a sample face detection."""
    return FaceDetection(
        bbox=BoundingBox(x1=120.0, y1=60.0, x2=200.0, y2=160.0),
        confidence=0.95,
        landmarks=[
            Landmark(x=140.0, y=90.0),
            Landmark(x=180.0, y=90.0),
            Landmark(x=160.0, y=120.0),
            Landmark(x=145.0, y=140.0),
            Landmark(x=175.0, y=140.0),
        ],
        track_id=TrackId(1),
    )


@pytest.fixture
def sample_quality() -> FaceQuality:
    """Create a sample face quality assessment."""
    return FaceQuality(
        score=0.8,
        level=FaceQualityLevel.HIGH,
        sharpness=0.9,
        brightness=0.6,
        yaw=5.0,
        pitch=3.0,
        roll=1.0,
        face_size=6400.0,
        occlusion_score=0.0,
        is_usable=True,
    )


@pytest.fixture
def metrics() -> MetricsCollector:
    """Create a fresh metrics collector."""
    return MetricsCollector()


@pytest.fixture
def mock_camera() -> MockCameraProvider:
    return MockCameraProvider()


@pytest.fixture
def mock_detector() -> MockPersonDetector:
    return MockPersonDetector()


@pytest.fixture
def mock_tracker() -> MockTracker:
    return MockTracker()


@pytest.fixture
def mock_face_detector() -> MockFaceDetector:
    return MockFaceDetector()


@pytest.fixture
def mock_quality() -> MockFaceQualityAnalyzer:
    return MockFaceQualityAnalyzer()


@pytest.fixture
def mock_liveness() -> MockLivenessProvider:
    return MockLivenessProvider()


@pytest.fixture
def mock_recognition() -> MockRecognitionProvider:
    return MockRecognitionProvider()


@pytest.fixture
def mock_evidence() -> MockEvidenceEngine:
    return MockEvidenceEngine()


@pytest.fixture
def mock_attendance() -> MockAttendanceEngine:
    return MockAttendanceEngine()


@pytest.fixture
def mock_visualization() -> MockVisualizationProvider:
    return MockVisualizationProvider()
