"""Camera subsystem types and metrics contracts.

Defines health states, backend choices, and camera metrics models.
"""

from __future__ import annotations

from datetime import datetime
from typing import Optional

from pydantic import BaseModel, ConfigDict, Field

from app.core.types import CameraHealthState, CaptureBackend

__all__ = [
    "CameraHealthState",
    "CaptureBackend",
    "CameraMetrics",
]


class CameraMetrics(BaseModel):
    """Real-time performance metrics for a camera source.

    Attributes:
        capture_fps: Actual frame rate of the capture worker thread.
        consumer_fps: Rate at which downstream consumer reads frames.
        display_fps: Rendering rate of preview window (if active).
        last_frame_id: Most recent monotonically increasing frame ID.
        last_frame_timestamp: Capture timestamp of the most recent frame.
        latest_frame_age_ms: Latency from frame capture to current instant.
        total_frames_captured: Cumulative count of frames acquired.
        total_frames_dropped: Count of frames overwritten in buffer before consumption.
        total_read_failures: Count of failed frame reads from source.
        average_capture_interval_ms: Mean interval between successive frames.
        uptime_seconds: Time elapsed since capture thread started.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    capture_fps: float = 0.0
    consumer_fps: float = 0.0
    display_fps: float = 0.0
    last_frame_id: int = 0
    last_frame_timestamp: Optional[datetime] = None
    latest_frame_age_ms: float = 0.0
    total_frames_captured: int = 0
    total_frames_dropped: int = 0
    total_read_failures: int = 0
    average_capture_interval_ms: float = 0.0
    uptime_seconds: float = 0.0
