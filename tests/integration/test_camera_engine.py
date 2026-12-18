"""Integration tests for the real-time camera capture engine.

Validates asynchronous capture, latest-frame buffering, no latency accumulation,
metric tracking, and clean shutdown under slow consumer conditions.
"""

from __future__ import annotations

import time
from pathlib import Path

import pytest

from app.camera.display import CameraPreviewRenderer
from app.camera.video_file import VideoFileCameraProvider, create_synthetic_video
from app.config.schema import CameraConfig
from app.core.contracts import Frame


class TestCameraEngineRealTimeBehavior:
    """Test real-time performance and anti-latency guarantees."""

    def test_no_latency_accumulation_under_slow_consumer(self, tmp_path: Path) -> None:
        """CRITICAL ACCEPTANCE TEST: Slow downstream processing must NEVER cause accumulating latency."""
        video_path = str(tmp_path / "latency_test.mp4")
        create_synthetic_video(video_path, num_frames=60, resolution=(320, 240), fps=30.0)

        cfg = CameraConfig(
            provider="file",
            source=video_path,
            resolution=(320, 240),
            fps=30,
            source_id="slow_consumer_cam",
            loop=True,
        )
        camera = VideoFileCameraProvider(config=cfg)
        camera.initialize()

        frame_ages: list[float] = []

        try:
            # Simulate a slow consumer (takes ~80ms per cycle, like heavy AI models)
            for _ in range(6):
                time.sleep(0.08)  # Slow processing step
                frame = camera.read_frame()
                assert frame is not None
                frame_ages.append(frame.age_ms)

            # Verification:
            # If frames were queued (FIFO queue), latency would grow: 80ms, 160ms, 240ms, 320ms, 400ms...
            # With LatestFrameBuffer (size 1), the newest frame is always retrieved.
            # Even on cycle 6, frame age must remain low (<100ms) rather than 500ms!
            assert len(frame_ages) == 6
            last_age = frame_ages[-1]
            first_age = frame_ages[0]

            # The age should not have grown by 400ms
            assert last_age < 120.0, f"Latency accumulated! Last frame age was {last_age:.1f}ms"

            # Check that frames were intentionally dropped by buffer
            status = camera.get_status()
            assert status.frames_dropped > 0, "Buffer should have dropped stale frames"

        finally:
            camera.shutdown()

    def test_frame_metadata_integrity(self, tmp_path: Path) -> None:
        """Every captured frame must carry monotonic sequence numbers, timestamps, and resolution."""
        video_path = str(tmp_path / "metadata_test.mp4")
        create_synthetic_video(video_path, num_frames=20, resolution=(320, 240), fps=30.0)

        cfg = CameraConfig(
            provider="file",
            source=video_path,
            resolution=(320, 240),
            fps=30,
            source_id="meta_cam",
            loop=True,
        )
        camera = VideoFileCameraProvider(config=cfg)
        camera.initialize()

        previous_seq = 0
        frames: list[Frame] = []

        try:
            for _ in range(5):
                frame = camera.read_frame_blocking(timeout=1.0)
                if frame is not None:
                    frames.append(frame)
                    assert frame.sequence_number > previous_seq
                    previous_seq = frame.sequence_number
                    assert frame.source_id == "meta_cam"
                    assert frame.resolution == (320, 240)
                    assert frame.frame_id == frame.sequence_number
                    assert frame.age_ms >= 0.0
                    assert frame.width == 320
                    assert frame.height == 240

            assert len(frames) >= 3
        finally:
            camera.shutdown()

    def test_preview_renderer_hud(self, tmp_path: Path) -> None:
        """Test CameraPreviewRenderer HUD rendering does not raise exceptions."""
        video_path = str(tmp_path / "preview_test.mp4")
        create_synthetic_video(video_path, num_frames=10, resolution=(320, 240), fps=30.0)

        camera = VideoFileCameraProvider(source_path=video_path, resolution=(320, 240))
        camera.initialize()
        renderer = CameraPreviewRenderer(window_name="TestPreview", show_hud=True)

        try:
            frame = camera.read_frame()
            assert frame is not None
            # Draw HUD on frame
            annotated = renderer._draw_hud(frame.image.copy(), frame, camera.get_metrics(), camera.get_status())
            assert annotated.shape == frame.image.shape
        finally:
            camera.shutdown()
            renderer.close()
