"""Unit tests for DetectionResult and related contracts."""

from __future__ import annotations

from datetime import datetime, timezone

import numpy as np
import pytest

from app.core.contracts import BoundingBox, DetectionResult, Frame, PersonDetection


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def sample_frame() -> Frame:
    return Frame(
        image=np.zeros((480, 640, 3), dtype=np.uint8),
        timestamp=datetime(2024, 1, 15, 10, 0, 0, tzinfo=timezone.utc),
        sequence_number=42,
        source_id="cam_front",
    )


@pytest.fixture
def sample_bbox() -> BoundingBox:
    return BoundingBox(x1=10.0, y1=20.0, x2=110.0, y2=220.0)


@pytest.fixture
def sample_detection(sample_bbox: BoundingBox) -> PersonDetection:
    return PersonDetection(bbox=sample_bbox, confidence=0.87, class_id=0)


# ---------------------------------------------------------------------------
# BoundingBox tests
# ---------------------------------------------------------------------------

class TestBoundingBox:
    def test_width(self, sample_bbox: BoundingBox) -> None:
        assert sample_bbox.width == pytest.approx(100.0)

    def test_height(self, sample_bbox: BoundingBox) -> None:
        assert sample_bbox.height == pytest.approx(200.0)

    def test_area(self, sample_bbox: BoundingBox) -> None:
        assert sample_bbox.area == pytest.approx(20000.0)

    def test_center(self, sample_bbox: BoundingBox) -> None:
        cx, cy = sample_bbox.center
        assert cx == pytest.approx(60.0)
        assert cy == pytest.approx(120.0)

    def test_zero_area_degenerate_box(self) -> None:
        b = BoundingBox(x1=5.0, y1=5.0, x2=5.0, y2=5.0)
        assert b.area == 0.0

    def test_frozen_immutable(self, sample_bbox: BoundingBox) -> None:
        with pytest.raises(Exception):
            sample_bbox.x1 = 999.0  # type: ignore[misc]

    def test_confidence_bounds(self) -> None:
        with pytest.raises(Exception):
            PersonDetection(
                bbox=BoundingBox(x1=0, y1=0, x2=10, y2=10),
                confidence=1.5,
            )
        with pytest.raises(Exception):
            PersonDetection(
                bbox=BoundingBox(x1=0, y1=0, x2=10, y2=10),
                confidence=-0.1,
            )


# ---------------------------------------------------------------------------
# PersonDetection tests
# ---------------------------------------------------------------------------

class TestPersonDetection:
    def test_class_id_default(self, sample_bbox: BoundingBox) -> None:
        det = PersonDetection(bbox=sample_bbox, confidence=0.5)
        assert det.class_id == 0

    def test_frozen(self, sample_detection: PersonDetection) -> None:
        with pytest.raises(Exception):
            sample_detection.confidence = 0.0  # type: ignore[misc]

    def test_valid_boundary_confidence(self, sample_bbox: BoundingBox) -> None:
        d0 = PersonDetection(bbox=sample_bbox, confidence=0.0)
        d1 = PersonDetection(bbox=sample_bbox, confidence=1.0)
        assert d0.confidence == 0.0
        assert d1.confidence == 1.0


# ---------------------------------------------------------------------------
# DetectionResult tests
# ---------------------------------------------------------------------------

class TestDetectionResult:
    def test_from_frame_propagates_metadata(
        self,
        sample_frame: Frame,
        sample_detection: PersonDetection,
    ) -> None:
        result = DetectionResult.from_frame(
            frame=sample_frame,
            detections=[sample_detection],
            inference_ms=12.5,
            model_name="yolo/yolov8n.pt",
        )
        assert result.frame_id == 42
        assert result.timestamp == sample_frame.timestamp
        assert result.source_id == "cam_front"
        assert result.inference_ms == pytest.approx(12.5)
        assert result.model_name == "yolo/yolov8n.pt"
        assert result.frame_width == 640
        assert result.frame_height == 480

    def test_person_count_property(
        self,
        sample_frame: Frame,
        sample_detection: PersonDetection,
    ) -> None:
        result = DetectionResult.from_frame(
            frame=sample_frame,
            detections=[sample_detection, sample_detection],
        )
        assert result.person_count == 2

    def test_empty_detections(self, sample_frame: Frame) -> None:
        result = DetectionResult.from_frame(frame=sample_frame, detections=[])
        assert result.person_count == 0
        assert result.detections == []

    def test_frozen_immutable(
        self,
        sample_frame: Frame,
        sample_detection: PersonDetection,
    ) -> None:
        result = DetectionResult.from_frame(
            frame=sample_frame, detections=[sample_detection]
        )
        with pytest.raises(Exception):
            result.frame_id = 999  # type: ignore[misc]

    def test_direct_construction(self) -> None:
        ts = datetime.now(timezone.utc)
        result = DetectionResult(
            frame_id=1,
            timestamp=ts,
            source_id="cam_0",
            detections=[],
            inference_ms=0.0,
            frame_width=1280,
            frame_height=720,
            model_name="yolo/yolov8n.pt",
        )
        assert result.frame_id == 1
        assert result.source_id == "cam_0"
        assert result.frame_width == 1280

    def test_frame_id_non_negative(self) -> None:
        ts = datetime.now(timezone.utc)
        with pytest.raises(Exception):
            DetectionResult(frame_id=-1, timestamp=ts)

    def test_inference_ms_non_negative(self) -> None:
        ts = datetime.now(timezone.utc)
        with pytest.raises(Exception):
            DetectionResult(frame_id=0, timestamp=ts, inference_ms=-1.0)
