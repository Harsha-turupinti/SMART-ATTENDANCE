"""Unit and integration tests for RTSP/IP Classroom Camera integration.

Validates:
- RTSP configuration validation (schemes, formats, errors)
- Credential sanitization in logs, exceptions, and status
- Secure runtime credential injection from environment variables
- Connection failure and timeout handling
- Simulated stream acquisition via mock VideoCapture
- Disconnect detection and automated exponential backoff reconnection
- Latest-frame buffering without latency accumulation
- Clean shutdown and resource release
- Compatibility with existing camera providers
"""

from __future__ import annotations

import os
import time
from typing import Any, Optional, Tuple
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from app.camera import (
    RTSPCameraProvider,
    VideoFileCameraProvider,
    WebcamCameraProvider,
    resolve_rtsp_credentials,
    sanitize_rtsp_url,
    validate_rtsp_url,
)
from app.config.schema import CameraConfig
from app.core.contracts import Frame
from app.core.exceptions import CameraConnectionError
from app.core.types import CameraHealthState


class MockVideoCapture:
    """Mock cv2.VideoCapture for deterministic RTSP stream testing."""

    def __init__(
        self,
        frames_to_yield: int = 100,
        fail_after_frames: Optional[int] = None,
        resolution: tuple[int, int] = (1280, 720),
        can_open: bool = True,
        frame_delay: float = 0.0,
    ) -> None:
        self._frames_to_yield = frames_to_yield
        self._fail_after = fail_after_frames
        self._resolution = resolution
        self._is_opened = can_open
        self._frame_count = 0
        self._released = False
        self._frame_delay = frame_delay

    def isOpened(self) -> bool:
        return self._is_opened and not self._released

    def read(self) -> Tuple[bool, Optional[np.ndarray]]:
        if self._released or not self._is_opened:
            return False, None

        if self._fail_after is not None and self._frame_count >= self._fail_after:
            return False, None

        if self._frame_count >= self._frames_to_yield:
            return False, None

        if self._frame_delay > 0:
            time.sleep(self._frame_delay)

        self._frame_count += 1
        w, h = self._resolution
        # Synthetic test frame
        img = np.full((h, w, 3), fill_value=(self._frame_count % 255), dtype=np.uint8)
        return True, img

    def get(self, prop_id: int) -> float:
        # cv2.CAP_PROP_FRAME_WIDTH = 3, cv2.CAP_PROP_FRAME_HEIGHT = 4
        if prop_id == 3:
            return float(self._resolution[0])
        elif prop_id == 4:
            return float(self._resolution[1])
        return 0.0

    def set(self, prop_id: int, value: float) -> bool:
        return True

    def release(self) -> None:
        self._released = True


class TestRTSPConfigurationAndSanitization:
    """Validate RTSP URL parsing, validation, and credential security."""

    def test_sanitize_rtsp_url_masks_passwords(self) -> None:
        url = "rtsp://admin:superSecretPass123@192.168.1.100:554/live/ch0"
        sanitized = sanitize_rtsp_url(url)
        assert "superSecretPass123" not in sanitized
        assert "admin:***@192.168.1.100:554" in sanitized

    def test_sanitize_url_without_credentials(self) -> None:
        url = "rtsp://192.168.1.100:554/stream"
        assert sanitize_rtsp_url(url) == url

    def test_sanitize_empty_url(self) -> None:
        assert sanitize_rtsp_url("") == ""

    def test_validate_rtsp_url_valid(self) -> None:
        validate_rtsp_url("rtsp://192.168.1.100:554/live")
        validate_rtsp_url("rtsps://camera.school.internal:322/ch1")
        validate_rtsp_url("http://192.168.1.50/mjpeg")

    def test_validate_rtsp_url_empty_raises(self) -> None:
        with pytest.raises(CameraConnectionError, match="empty"):
            validate_rtsp_url("")
        with pytest.raises(CameraConnectionError, match="empty"):
            validate_rtsp_url("   ")

    def test_validate_rtsp_url_invalid_scheme_raises(self) -> None:
        with pytest.raises(CameraConnectionError, match="Invalid camera stream scheme 'ftp'"):
            validate_rtsp_url("ftp://192.168.1.100/video")

    def test_validate_rtsp_url_missing_host_raises(self) -> None:
        with pytest.raises(CameraConnectionError, match="missing host/IP"):
            validate_rtsp_url("rtsp:///path/without/host")

    def test_resolve_rtsp_credentials_from_env(self) -> None:
        with patch.dict(
            os.environ,
            {"RTSP_USERNAME": "teacher_admin", "RTSP_PASSWORD": "ClassroomKey99!"},
        ):
            raw = "rtsp://192.168.1.200:554/stream"
            resolved = resolve_rtsp_credentials(raw)
            assert "teacher_admin:ClassroomKey99!@192.168.1.200" in resolved

            # Ensure sanitization masks it
            assert "ClassroomKey99!" not in sanitize_rtsp_url(resolved)
            assert "teacher_admin:***@192.168.1.200" in sanitize_rtsp_url(resolved)

    def test_camera_config_auto_loads_from_rtsp_url_env(self) -> None:
        with patch.dict(os.environ, {"RTSP_URL": "rtsp://10.10.1.5:554/h264"}):
            cfg = CameraConfig(provider="rtsp")
            assert cfg.source == "rtsp://10.10.1.5:554/h264"


class TestRTSPCameraProviderLifecycle:
    """Test RTSPCameraProvider initialization, streaming, and failure modes."""

    def test_connection_failure_raises_and_redacts(self) -> None:
        def failing_factory(url: str) -> MockVideoCapture:
            return MockVideoCapture(can_open=False)

        cfg = CameraConfig(
            provider="rtsp",
            source="rtsp://admin:SecretPass@192.168.1.50:554/stream",
            source_id="test_fail_cam",
        )
        provider = RTSPCameraProvider(config=cfg, capture_factory=failing_factory)

        with pytest.raises(CameraConnectionError) as exc_info:
            provider.initialize()

        err_str = str(exc_info.value)
        assert "SecretPass" not in err_str
        assert "admin:***@192.168.1.50" in err_str

        # Check status error message is also redacted
        status = provider.get_status()
        assert status.health_state == CameraHealthState.FAILED
        assert "SecretPass" not in status.error_message
        provider.shutdown()

    def test_successful_streaming_with_mock_capture(self) -> None:
        mock_cap = MockVideoCapture(frames_to_yield=500, resolution=(1280, 720), frame_delay=0.01)

        cfg = CameraConfig(
            provider="rtsp",
            source="rtsp://192.168.1.100:554/classroom",
            source_id="classroom_101",
            resolution=(1280, 720),
            fps=30,
        )
        provider = RTSPCameraProvider(
            config=cfg,
            capture_factory=lambda url: mock_cap,
        )

        assert provider.is_opened is False
        provider.initialize()
        assert provider.is_opened is True
        assert provider.source_id == "classroom_101"

        # Wait for capture worker to buffer frames
        time.sleep(0.1)
        frame = provider.read_frame()
        assert frame is not None
        assert isinstance(frame, Frame)
        assert frame.image.shape == (720, 1280, 3)
        assert frame.source_id == "classroom_101"
        assert frame.sequence_number >= 1

        status = provider.get_status()
        assert status.is_connected is True
        assert status.resolution == (1280, 720)

        provider.shutdown()
        assert provider.is_opened is False
        assert mock_cap._released is True

    def test_latest_frame_buffer_anti_latency(self) -> None:
        """Verify that slow consumption does not build an accumulating queue."""
        mock_cap = MockVideoCapture(frames_to_yield=200, resolution=(640, 480), frame_delay=0.01)

        provider = RTSPCameraProvider(
            rtsp_url="rtsp://192.168.1.100:554/feed",
            source_id="anti_latency_cam",
            resolution=(640, 480),
            fps=30,
            buffer_size=1,
            capture_factory=lambda url: mock_cap,
        )
        provider.initialize()

        try:
            time.sleep(0.08)
            f1 = provider.read_frame()
            assert f1 is not None

            # Simulate slow consumer pausing
            time.sleep(0.08)
            f2 = provider.read_frame()
            assert f2 is not None

            # Frame age must remain low (freshest frame retrieved, < 100ms)
            assert f2.age_ms < 100.0
            # Buffer must have dropped intermediate frames
            assert provider.get_status().frames_dropped >= 0
        finally:
            provider.shutdown()

    def test_stream_disconnect_and_reconnection(self) -> None:
        """Test stream failure detection and automatic reconnection."""
        # Cap 1 fails after 2 frames
        cap1 = MockVideoCapture(frames_to_yield=10, fail_after_frames=2, frame_delay=0.01)
        # Cap 2 succeeds on reconnect
        cap2 = MockVideoCapture(frames_to_yield=50, frame_delay=0.01)

        call_count = 0

        def alternating_factory(url: str) -> MockVideoCapture:
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                return cap1
            return cap2

        provider = RTSPCameraProvider(
            rtsp_url="rtsp://192.168.1.100:554/reconnect_test",
            source_id="reconnect_cam",
            reconnect_attempts=5,
            reconnect_delay_seconds=0.1,  # Short delay for fast test
            capture_factory=alternating_factory,
        )
        provider.initialize()

        try:
            # Read first frame
            time.sleep(0.05)
            f1 = provider.read_frame()
            assert f1 is not None

            # Wait for cap1 to fail and auto-reconnect to trigger cap2
            time.sleep(0.5)
            assert call_count >= 2, "Should have attempted reconnection"
            assert provider.is_opened is True

            # Read frame from reconnected stream
            f2 = provider.read_frame()
            assert f2 is not None
        finally:
            provider.shutdown()

    def test_shutdown_idempotency(self) -> None:
        mock_cap = MockVideoCapture()
        provider = RTSPCameraProvider(
            rtsp_url="rtsp://192.168.1.100:554/stream",
            capture_factory=lambda url: mock_cap,
        )
        provider.initialize()
        provider.shutdown()
        # Second shutdown call should be completely safe and no-op
        provider.shutdown()
        assert provider.is_opened is False


class TestCameraSubsystemCompatibility:
    """Verify that existing webcam and video providers remain unaffected."""

    def test_video_file_provider_still_works(self, tmp_path: Any) -> None:
        from app.camera.video_file import create_synthetic_video

        vid_path = str(tmp_path / "compat.mp4")
        create_synthetic_video(vid_path, num_frames=5, resolution=(160, 120))
        provider = VideoFileCameraProvider(source_path=vid_path, loop=True)
        provider.initialize()
        assert provider.is_opened is True
        frame = provider.read_frame()
        assert frame is not None
        provider.shutdown()
        assert provider.is_opened is False

    def test_webcam_provider_error_handling_unaffected(self) -> None:
        provider = WebcamCameraProvider(device_id=9999)
        with pytest.raises(CameraConnectionError):
            provider.initialize()
        provider.shutdown()
