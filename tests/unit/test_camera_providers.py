"""Unit tests for concrete CameraProvider implementations."""

from __future__ import annotations

import time
from pathlib import Path

import pytest

from app.camera.rtsp import RTSPCameraProvider
from app.camera.video_file import VideoFileCameraProvider, create_synthetic_video
from app.camera.webcam import WebcamCameraProvider
from app.config.schema import CameraConfig
from app.core.exceptions import CameraConnectionError
from app.factory.registry import ProviderRegistry


class TestVideoFileCameraProvider:
    """Test VideoFileCameraProvider frame delivery and looping."""

    def test_synthetic_video_generation_and_playback(self, tmp_path: Path) -> None:
        video_path = str(tmp_path / "test_video.mp4")
        create_synthetic_video(video_path, num_frames=15, resolution=(320, 240), fps=30.0)

        cfg = CameraConfig(
            provider="file",
            source=video_path,
            resolution=(320, 240),
            fps=30,
            source_id="test_video_source",
            loop=True,
        )
        provider = VideoFileCameraProvider(config=cfg)

        assert provider.is_opened is False
        provider.initialize()
        assert provider.is_opened is True
        assert provider.source_id == "test_video_source"

        # Read frames
        frame = provider.read_frame()
        assert frame is not None
        assert frame.image.shape == (240, 320, 3)
        assert frame.sequence_number >= 1
        assert frame.source_id == "test_video_source"

        # Check metrics and status
        status = provider.get_status()
        assert status.is_connected is True
        assert status.frames_captured >= 1

        metrics = provider.get_metrics()
        assert metrics.total_frames_captured >= 1

        provider.shutdown()
        assert provider.is_opened is False

    def test_auto_generates_file_if_missing(self) -> None:
        # If no file exists, auto-creates synthetic video
        provider = VideoFileCameraProvider(
            source_path="nonexistent_path/fake_video.mp4",
            resolution=(320, 240),
            source_id="auto_gen_test",
            loop=True,
        )
        provider.initialize()
        assert provider.is_opened is True
        frame = provider.read_frame()
        assert frame is not None
        provider.shutdown()


class TestWebcamCameraProvider:
    """Test WebcamCameraProvider error handling on invalid devices."""

    def test_invalid_device_id_raises_connection_error(self) -> None:
        # Device index 99999 is invalid
        cfg = CameraConfig(
            provider="webcam",
            device_id=99999,
            source_id="invalid_webcam",
        )
        provider = WebcamCameraProvider(config=cfg)

        with pytest.raises(CameraConnectionError):
            provider.initialize()

        assert provider.is_opened is False
        status = provider.get_status()
        assert status.is_connected is False
        provider.shutdown()


class TestRTSPCameraProvider:
    """Test RTSPCameraProvider configuration and empty URL failure."""

    def test_empty_url_raises_connection_error(self) -> None:
        cfg = CameraConfig(
            provider="rtsp",
            source="",
            source_id="empty_rtsp",
        )
        provider = RTSPCameraProvider(config=cfg)

        with pytest.raises(CameraConnectionError):
            provider.initialize()

        assert provider.is_opened is False
        provider.shutdown()


from app.camera import register_camera_providers


class TestProviderRegistryIntegration:
    """Test that all camera providers are correctly registered."""

    @pytest.fixture(autouse=True)
    def ensure_registered(self) -> None:
        register_camera_providers()

    def test_camera_providers_registered(self) -> None:
        assert ProviderRegistry.has("camera", "webcam")
        assert ProviderRegistry.has("camera", "file")
        assert ProviderRegistry.has("camera", "video")
        assert ProviderRegistry.has("camera", "rtsp")
        assert ProviderRegistry.has("camera", "ipcamera")


    def test_create_video_provider_from_registry(self, tmp_path: Path) -> None:
        video_path = str(tmp_path / "reg_test.mp4")
        create_synthetic_video(video_path, num_frames=10, resolution=(160, 120))

        provider = ProviderRegistry.create(
            "camera",
            "file",
            source_path=video_path,
            resolution=(160, 120),
            source_id="registry_cam",
        )
        assert isinstance(provider, VideoFileCameraProvider)
        assert provider.source_id == "registry_cam"
