"""Unit tests for camera configuration and field normalization."""

from __future__ import annotations

import pytest

from app.config.manager import ConfigManager
from app.config.schema import CameraConfig
from app.core.exceptions import ConfigValidationError


class TestCameraConfigNormalization:
    """Test flexible camera configuration normalization."""

    def test_default_camera_config(self) -> None:
        cfg = CameraConfig()
        assert cfg.provider == "webcam"
        assert cfg.device_id == 0
        assert cfg.resolution == (1280, 720)
        assert cfg.fps == 30
        assert cfg.source_id == "camera_0"
        assert cfg.backend == "auto"
        assert cfg.buffer_size == 1
        assert cfg.loop is False

    def test_device_index_alias(self) -> None:
        cfg = CameraConfig.model_validate({"device_index": 2})
        assert cfg.device_id == 2

    def test_url_alias_for_source(self) -> None:
        cfg = CameraConfig.model_validate({"url": "rtsp://192.168.1.100:554/h264"})
        assert cfg.source == "rtsp://192.168.1.100:554/h264"

    def test_width_height_alias_for_resolution(self) -> None:
        cfg = CameraConfig.model_validate({"width": 1920, "height": 1080})
        assert cfg.resolution == (1920, 1080)

    def test_requested_fps_alias(self) -> None:
        cfg = CameraConfig.model_validate({"requested_fps": 60})
        assert cfg.fps == 60

    def test_combined_legacy_style_dict(self) -> None:
        # Prompt's example YAML:
        # camera:
        #   provider: webcam
        #   device_index: 1
        #   width: 1280
        #   height: 720
        #   requested_fps: 30
        cfg = CameraConfig.model_validate({
            "provider": "webcam",
            "device_index": 1,
            "width": 1280,
            "height": 720,
            "requested_fps": 30,
        })
        assert cfg.provider == "webcam"
        assert cfg.device_id == 1
        assert cfg.resolution == (1280, 720)
        assert cfg.fps == 30

    def test_invalid_backend_rejected(self) -> None:
        with pytest.raises(ConfigValidationError):
            ConfigManager.from_dict({
                "camera": {"backend": "invalid_backend"},
            })

    def test_invalid_buffer_size_rejected(self) -> None:
        with pytest.raises(ConfigValidationError):
            ConfigManager.from_dict({
                "camera": {"buffer_size": 0},
            })

    def test_source_id_configured(self) -> None:
        cfg = CameraConfig.model_validate({"source_id": "classroom_camera_01"})
        assert cfg.source_id == "classroom_camera_01"
