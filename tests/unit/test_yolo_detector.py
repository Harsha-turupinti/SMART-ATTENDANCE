"""Unit tests for YoloPersonDetector with mocked ultralytics.

All tests mock the ultralytics YOLO model — no real inference, no network
access, no model download. Tests validate:
- Lifecycle management (initialize / detect / shutdown)
- YOLO result parsing and mapping to PersonDetection
- Frame metadata propagation in detect_with_result()
- Error handling (uninit, bad results, exceptions)
"""

from __future__ import annotations

import time
from datetime import datetime, timezone
from typing import Any
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from app.config.schema import DetectionConfig
from app.core.contracts import Frame


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_frame(
    width: int = 640,
    height: int = 480,
    seq: int = 1,
    source_id: str = "cam_front",
) -> Frame:
    return Frame(
        image=np.zeros((height, width, 3), dtype=np.uint8),
        timestamp=datetime.now(timezone.utc),
        sequence_number=seq,
        source_id=source_id,
    )


def _make_yolo_result(boxes_data: list[tuple[float, float, float, float, float, int]]) -> Any:
    """Build a mock ultralytics Results object.

    boxes_data: list of (x1, y1, x2, y2, conf, cls)
    """
    result = MagicMock()

    if not boxes_data:
        result.boxes = None
        return result

    # Build numpy arrays
    xyxy = np.array([[b[0], b[1], b[2], b[3]] for b in boxes_data], dtype=np.float32)
    confs = np.array([b[4] for b in boxes_data], dtype=np.float32)
    classes = np.array([b[5] for b in boxes_data], dtype=np.float32)

    # Mock Tensors with .cpu().numpy() chain
    def _make_tensor(arr: np.ndarray) -> MagicMock:
        t = MagicMock()
        cpu = MagicMock()
        cpu.numpy.return_value = arr
        t.cpu.return_value = cpu
        return t

    boxes = MagicMock()
    boxes.xyxy = _make_tensor(xyxy)
    boxes.conf = _make_tensor(confs)
    boxes.cls = _make_tensor(classes)
    boxes.__len__ = lambda self: len(xyxy)

    result.boxes = boxes
    return result


def _make_config(**kwargs: Any) -> DetectionConfig:
    defaults = dict(
        model="yolov8n.pt",
        confidence_threshold=0.5,
        iou_threshold=0.45,
        device="cpu",
        warmup_frames=0,
        input_size=640,
        max_detections=100,
        half_precision=False,
    )
    defaults.update(kwargs)
    return DetectionConfig(**defaults)


# ---------------------------------------------------------------------------
# Tests: Lifecycle
# ---------------------------------------------------------------------------

class TestYoloDetectorLifecycle:
    def test_not_initialized_by_default(self) -> None:
        from app.detection.yolo_detector import YoloPersonDetector
        det = YoloPersonDetector(_make_config())
        assert not det.is_initialized

    def test_initialize_loads_model(self) -> None:
        from app.detection.yolo_detector import YoloPersonDetector

        mock_model = MagicMock()
        mock_model.predict.return_value = [_make_yolo_result([])]

        with patch("app.detection.yolo_detector.YOLO", return_value=mock_model, create=True):
            with patch.dict("sys.modules", {"ultralytics": MagicMock(YOLO=lambda m: mock_model)}):
                det = YoloPersonDetector(_make_config())
                det.initialize()
                assert det.is_initialized

    def test_initialize_twice_is_safe(self) -> None:
        from app.detection.yolo_detector import YoloPersonDetector

        mock_model = MagicMock()
        mock_model.predict.return_value = [_make_yolo_result([])]

        with patch.dict("sys.modules", {"ultralytics": MagicMock(YOLO=lambda m: mock_model)}):
            det = YoloPersonDetector(_make_config())
            det.initialize()
            det.initialize()  # Should not raise, just log warning
            assert det.is_initialized

    def test_shutdown_resets_initialized(self) -> None:
        from app.detection.yolo_detector import YoloPersonDetector

        mock_model = MagicMock()
        mock_model.predict.return_value = [_make_yolo_result([])]

        with patch.dict("sys.modules", {"ultralytics": MagicMock(YOLO=lambda m: mock_model)}):
            det = YoloPersonDetector(_make_config())
            det.initialize()
            assert det.is_initialized
            det.shutdown()
            assert not det.is_initialized

    def test_detect_before_init_raises(self) -> None:
        from app.detection.yolo_detector import YoloPersonDetector
        det = YoloPersonDetector(_make_config())
        with pytest.raises(RuntimeError, match="before initialize"):
            det.detect(_make_frame())

    def test_model_name_property(self) -> None:
        from app.detection.yolo_detector import YoloPersonDetector
        det = YoloPersonDetector(_make_config(model="yolov8s.pt"))
        assert det.model_name == "yolo/yolov8s.pt"


# ---------------------------------------------------------------------------
# Tests: Detection output mapping
# ---------------------------------------------------------------------------

class TestYoloDetectorMapping:
    @pytest.fixture
    def initialized_detector(self):
        from app.detection.yolo_detector import YoloPersonDetector

        self._mock_model = MagicMock()
        with patch.dict("sys.modules", {"ultralytics": MagicMock(YOLO=lambda m: self._mock_model)}):
            det = YoloPersonDetector(_make_config())
            det.initialize()
        return det

    def _run_detect(self, detector, boxes_data, frame=None):
        """Helper: set mock return and call detect()."""
        detector._model = MagicMock()
        detector._model.predict.return_value = [_make_yolo_result(boxes_data)]
        return detector.detect(frame or _make_frame())

    def test_empty_detections(self, initialized_detector) -> None:
        initialized_detector._model = MagicMock()
        initialized_detector._model.predict.return_value = [_make_yolo_result([])]
        results = initialized_detector.detect(_make_frame())
        assert results == []

    def test_single_person_detected(self, initialized_detector) -> None:
        # (x1, y1, x2, y2, conf, cls=0)
        boxes = [(50.0, 100.0, 200.0, 400.0, 0.92, 0)]
        results = self._run_detect(initialized_detector, boxes)
        assert len(results) == 1
        det = results[0]
        assert det.bbox.x1 == pytest.approx(50.0)
        assert det.bbox.y1 == pytest.approx(100.0)
        assert det.bbox.x2 == pytest.approx(200.0)
        assert det.bbox.y2 == pytest.approx(400.0)
        assert det.confidence == pytest.approx(0.92)
        assert det.class_id == 0

    def test_multiple_persons(self, initialized_detector) -> None:
        boxes = [
            (10.0, 20.0, 100.0, 300.0, 0.85, 0),
            (200.0, 50.0, 350.0, 400.0, 0.78, 0),
            (400.0, 100.0, 500.0, 350.0, 0.91, 0),
        ]
        results = self._run_detect(initialized_detector, boxes)
        assert len(results) == 3

    def test_non_person_class_filtered_out(self, initialized_detector) -> None:
        """Class 1 (bicycle) must be filtered even if returned by model."""
        boxes = [
            (10.0, 20.0, 100.0, 300.0, 0.88, 0),   # person — keep
            (200.0, 50.0, 350.0, 400.0, 0.79, 1),   # bicycle — discard
        ]
        results = self._run_detect(initialized_detector, boxes)
        assert len(results) == 1
        assert results[0].class_id == 0

    def test_out_of_frame_coords_clamped(self, initialized_detector) -> None:
        """Coordinates beyond frame dimensions must be clamped."""
        frame = _make_frame(width=640, height=480)
        boxes = [(-50.0, -100.0, 700.0, 600.0, 0.88, 0)]
        initialized_detector._model = MagicMock()
        initialized_detector._model.predict.return_value = [_make_yolo_result(boxes)]
        results = initialized_detector.detect(frame)
        assert len(results) == 1
        assert results[0].bbox.x1 == pytest.approx(0.0)
        assert results[0].bbox.y1 == pytest.approx(0.0)
        assert results[0].bbox.x2 == pytest.approx(640.0)
        assert results[0].bbox.y2 == pytest.approx(480.0)

    def test_degenerate_box_skipped(self, initialized_detector) -> None:
        """Zero-area boxes (x2<=x1 or y2<=y1) must be discarded."""
        boxes = [(100.0, 100.0, 100.0, 200.0, 0.9, 0)]  # zero width
        results = self._run_detect(initialized_detector, boxes)
        assert results == []

    def test_inference_exception_returns_empty(self, initialized_detector) -> None:
        initialized_detector._model = MagicMock()
        initialized_detector._model.predict.side_effect = RuntimeError("GPU OOM")
        results = initialized_detector.detect(_make_frame())
        assert results == []  # graceful degradation


# ---------------------------------------------------------------------------
# Tests: detect_with_result()
# ---------------------------------------------------------------------------

class TestDetectWithResult:
    @pytest.fixture
    def initialized_detector(self):
        from app.detection.yolo_detector import YoloPersonDetector
        mock_model = MagicMock()
        mock_model.predict.return_value = [_make_yolo_result([])]
        with patch.dict("sys.modules", {"ultralytics": MagicMock(YOLO=lambda m: mock_model)}):
            det = YoloPersonDetector(_make_config())
            det.initialize()
        det._model = mock_model
        return det

    def test_propagates_frame_id(self, initialized_detector) -> None:
        frame = _make_frame(seq=99, source_id="cam_rear")
        initialized_detector._model.predict.return_value = [
            _make_yolo_result([(10.0, 10.0, 100.0, 200.0, 0.9, 0)])
        ]
        result = initialized_detector.detect_with_result(frame)
        assert result.frame_id == 99
        assert result.source_id == "cam_rear"

    def test_propagates_timestamp(self, initialized_detector) -> None:
        ts = datetime(2024, 6, 1, 12, 0, 0, tzinfo=timezone.utc)
        frame = Frame(
            image=np.zeros((480, 640, 3), dtype=np.uint8),
            timestamp=ts,
            sequence_number=5,
            source_id="cam_0",
        )
        initialized_detector._model.predict.return_value = [_make_yolo_result([])]
        result = initialized_detector.detect_with_result(frame)
        assert result.timestamp == ts

    def test_inference_ms_is_positive(self, initialized_detector) -> None:
        initialized_detector._model.predict.return_value = [_make_yolo_result([])]
        result = initialized_detector.detect_with_result(_make_frame())
        assert result.inference_ms >= 0.0

    def test_model_name_in_result(self, initialized_detector) -> None:
        initialized_detector._model.predict.return_value = [_make_yolo_result([])]
        result = initialized_detector.detect_with_result(_make_frame())
        assert result.model_name == "yolo/yolov8n.pt"

    def test_frame_dimensions_in_result(self, initialized_detector) -> None:
        frame = _make_frame(width=1280, height=720)
        initialized_detector._model.predict.return_value = [_make_yolo_result([])]
        result = initialized_detector.detect_with_result(frame)
        assert result.frame_width == 1280
        assert result.frame_height == 720

    def test_warmup_calls_predict(self) -> None:
        """Warmup inferences must call model.predict() the configured number of times."""
        from app.detection.yolo_detector import YoloPersonDetector
        mock_model = MagicMock()
        mock_model.predict.return_value = [_make_yolo_result([])]
        cfg = _make_config(warmup_frames=3)
        with patch.dict("sys.modules", {"ultralytics": MagicMock(YOLO=lambda m: mock_model)}):
            det = YoloPersonDetector(cfg)
            det.initialize()
        # warmup_frames=3 calls predict 3 times during initialize
        assert mock_model.predict.call_count == 3
