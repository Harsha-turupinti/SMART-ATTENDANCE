"""Smart Attendance System — Camera Subsystem.

Provides high-performance, low-latency, hardware-independent camera providers
with asynchronous capture workers, latest-frame buffering, health monitoring,
and metrics tracking.
"""

from __future__ import annotations

from app.camera.buffer import LatestFrameBuffer
from app.camera.display import CameraPreviewRenderer
from app.camera.health import CameraHealthTracker
from app.camera.metrics import CameraMetricsTracker
from app.camera.reconnect import ExponentialBackoffPolicy, ReconnectPolicy
from app.camera.rtsp import (
    RTSPCameraProvider,
    resolve_rtsp_credentials,
    sanitize_rtsp_url,
    validate_rtsp_url,
)
from app.camera.types import CameraHealthState, CameraMetrics, CaptureBackend
from app.camera.video_file import VideoFileCameraProvider, create_synthetic_video
from app.camera.webcam import WebcamCameraProvider
from app.camera.worker import AsyncCaptureWorker
from app.factory.registry import ProviderRegistry

__all__ = [
    "LatestFrameBuffer",
    "WebcamCameraProvider",
    "VideoFileCameraProvider",
    "RTSPCameraProvider",
    "sanitize_rtsp_url",
    "validate_rtsp_url",
    "resolve_rtsp_credentials",
    "CameraMetrics",
    "CameraMetricsTracker",
    "CameraHealthTracker",
    "CameraHealthState",
    "CaptureBackend",
    "CameraPreviewRenderer",
    "AsyncCaptureWorker",
    "ReconnectPolicy",
    "ExponentialBackoffPolicy",
    "create_synthetic_video",
    "register_camera_providers",
]


def register_camera_providers() -> None:
    """Register all camera providers in the global ProviderRegistry."""
    ProviderRegistry.register("camera", "webcam", WebcamCameraProvider)
    ProviderRegistry.register("camera", "file", VideoFileCameraProvider)
    ProviderRegistry.register("camera", "video", VideoFileCameraProvider)
    ProviderRegistry.register("camera", "rtsp", RTSPCameraProvider)
    ProviderRegistry.register("camera", "ipcamera", RTSPCameraProvider)


# Auto-register on import
register_camera_providers()
