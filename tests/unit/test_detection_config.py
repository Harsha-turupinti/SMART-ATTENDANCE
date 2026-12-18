"""Unit tests for DetectionConfig schema."""

from __future__ import annotations

import pytest

from app.config.schema import DetectionConfig


class TestDetectionConfigDefaults:
    def test_default_provider(self) -> None:
        cfg = DetectionConfig()
        assert cfg.provider == "yolo"

    def test_default_model_is_yolov8n(self) -> None:
        cfg = DetectionConfig()
        assert cfg.model == "yolov8n.pt"

    def test_default_confidence_threshold(self) -> None:
        cfg = DetectionConfig()
        assert cfg.confidence_threshold == pytest.approx(0.5)

    def test_default_iou_threshold(self) -> None:
        cfg = DetectionConfig()
        assert cfg.iou_threshold == pytest.approx(0.45)

    def test_default_classes(self) -> None:
        cfg = DetectionConfig()
        assert cfg.classes == [0]

    def test_default_device(self) -> None:
        cfg = DetectionConfig()
        assert cfg.device == "auto"

    def test_default_half_precision(self) -> None:
        cfg = DetectionConfig()
        assert cfg.half_precision is False

    def test_default_input_size(self) -> None:
        cfg = DetectionConfig()
        assert cfg.input_size == 640

    def test_default_max_detections(self) -> None:
        cfg = DetectionConfig()
        assert cfg.max_detections == 100

    def test_default_warmup_frames(self) -> None:
        cfg = DetectionConfig()
        assert cfg.warmup_frames == 2


class TestDetectionConfigCustom:
    def test_custom_model(self) -> None:
        cfg = DetectionConfig(model="yolov8s.pt")
        assert cfg.model == "yolov8s.pt"

    def test_custom_confidence(self) -> None:
        cfg = DetectionConfig(confidence_threshold=0.3)
        assert cfg.confidence_threshold == pytest.approx(0.3)

    def test_custom_input_size(self) -> None:
        cfg = DetectionConfig(input_size=320)
        assert cfg.input_size == 320

    def test_custom_max_detections(self) -> None:
        cfg = DetectionConfig(max_detections=50)
        assert cfg.max_detections == 50

    def test_zero_warmup_frames_allowed(self) -> None:
        cfg = DetectionConfig(warmup_frames=0)
        assert cfg.warmup_frames == 0

    def test_device_cpu(self) -> None:
        cfg = DetectionConfig(device="cpu")
        assert cfg.device == "cpu"

    def test_device_cuda(self) -> None:
        cfg = DetectionConfig(device="cuda:0")
        assert cfg.device == "cuda:0"


class TestDetectionConfigValidation:
    def test_confidence_too_high(self) -> None:
        with pytest.raises(Exception):
            DetectionConfig(confidence_threshold=1.5)

    def test_confidence_negative(self) -> None:
        with pytest.raises(Exception):
            DetectionConfig(confidence_threshold=-0.1)

    def test_iou_too_high(self) -> None:
        with pytest.raises(Exception):
            DetectionConfig(iou_threshold=1.1)

    def test_iou_negative(self) -> None:
        with pytest.raises(Exception):
            DetectionConfig(iou_threshold=-0.1)

    def test_input_size_too_small(self) -> None:
        with pytest.raises(Exception):
            DetectionConfig(input_size=8)

    def test_input_size_too_large(self) -> None:
        with pytest.raises(Exception):
            DetectionConfig(input_size=9999)

    def test_max_detections_zero(self) -> None:
        with pytest.raises(Exception):
            DetectionConfig(max_detections=0)

    def test_max_detections_too_large(self) -> None:
        with pytest.raises(Exception):
            DetectionConfig(max_detections=9999)

    def test_warmup_frames_negative(self) -> None:
        with pytest.raises(Exception):
            DetectionConfig(warmup_frames=-1)

    def test_warmup_frames_too_large(self) -> None:
        with pytest.raises(Exception):
            DetectionConfig(warmup_frames=99)

    def test_extra_fields_forbidden(self) -> None:
        with pytest.raises(Exception):
            DetectionConfig(unknown_field="value")  # type: ignore[call-arg]
