"""Unit tests for CameraHealthTracker and camera state transitions."""

from __future__ import annotations

from datetime import datetime, timezone

import pytest

from app.camera.health import CameraHealthTracker
from app.core.exceptions import InvalidStateTransition
from app.core.types import CameraHealthState


class TestCameraHealthTrackerLifecycle:
    """Test camera lifecycle state transitions."""

    def test_initial_state_is_stopped(self) -> None:
        tracker = CameraHealthTracker(source_id="test_cam")
        assert tracker.state == CameraHealthState.STOPPED
        assert tracker.is_connected is False
        assert tracker.is_streaming is False
        status = tracker.get_status()
        assert status.is_connected is False
        assert status.health_state == CameraHealthState.STOPPED

    def test_happy_path_transitions(self) -> None:
        tracker = CameraHealthTracker(source_id="test_cam", target_fps=30.0)

        tracker.transition_to(CameraHealthState.INITIALIZING)
        assert tracker.state == CameraHealthState.INITIALIZING

        tracker.transition_to(CameraHealthState.CONNECTING)
        assert tracker.state == CameraHealthState.CONNECTING

        tracker.transition_to(CameraHealthState.CONNECTED)
        assert tracker.state == CameraHealthState.CONNECTED
        assert tracker.is_connected is True
        assert tracker.is_streaming is False

        # First frame triggers streaming
        tracker.record_frame(datetime.now(timezone.utc))
        assert tracker.state == CameraHealthState.STREAMING
        assert tracker.is_streaming is True

        # Stop
        tracker.transition_to(CameraHealthState.STOPPED)
        assert tracker.state == CameraHealthState.STOPPED
        assert tracker.is_connected is False

    def test_disconnect_and_reconnect_path(self) -> None:
        tracker = CameraHealthTracker(source_id="test_cam")
        tracker.transition_to(CameraHealthState.INITIALIZING)
        tracker.transition_to(CameraHealthState.CONNECTING)
        tracker.transition_to(CameraHealthState.CONNECTED)
        tracker.transition_to(CameraHealthState.STREAMING)

        # Connection lost
        tracker.transition_to(CameraHealthState.DISCONNECTED, error_message="Signal lost")
        assert tracker.state == CameraHealthState.DISCONNECTED
        assert tracker.is_connected is False
        assert tracker.error_message == "Signal lost"

        # Reconnect
        tracker.transition_to(CameraHealthState.RECONNECTING)
        assert tracker.state == CameraHealthState.RECONNECTING
        assert tracker.get_status().reconnect_count == 1

        tracker.transition_to(CameraHealthState.CONNECTED)
        assert tracker.state == CameraHealthState.CONNECTED
        assert tracker.error_message == ""  # Cleared on success

    def test_invalid_transition_raises_error(self) -> None:
        tracker = CameraHealthTracker(source_id="test_cam")
        # Cannot jump from STOPPED directly to STREAMING
        with pytest.raises(InvalidStateTransition) as exc_info:
            tracker.transition_to(CameraHealthState.STREAMING)

        assert exc_info.value.current_state == CameraHealthState.STOPPED.value
        assert exc_info.value.target_state == CameraHealthState.STREAMING.value
        # State must remain unchanged
        assert tracker.state == CameraHealthState.STOPPED

    def test_counters_and_status_generation(self) -> None:
        tracker = CameraHealthTracker(source_id="cam_counters", resolution=(1920, 1080), target_fps=60.0)
        tracker.transition_to(CameraHealthState.INITIALIZING)
        tracker.transition_to(CameraHealthState.CONNECTING)
        tracker.transition_to(CameraHealthState.CONNECTED)

        tracker.record_frame(datetime.now(timezone.utc))
        tracker.record_frame(datetime.now(timezone.utc))
        tracker.record_read_failure("Read timeout")
        tracker.record_dropped_frames(3)

        status = tracker.get_status(current_fps=59.5)
        assert status.source_id == "cam_counters"
        assert status.resolution == (1920, 1080)
        assert status.fps == 59.5
        assert status.frames_captured == 2
        assert status.read_failures == 1
        assert status.frames_dropped == 3
        assert status.is_connected is True
        assert status.uptime_seconds >= 0.0
