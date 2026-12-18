"""Phase 3 — Multi-Object Person Tracking subsystem.

Exports the public API for the tracking module and registers the
ByteTrackTracker and BoTSortTracker providers with the factory registry.

Public API:
    ByteTrackTracker        — Native ByteTrack implementation
    BoTSortTracker          — BoT-SORT tracker implementation
    TrackerWorker           — Background tracking daemon thread
    LatestTrackingBuffer    — Single-slot thread-safe tracking result buffer
    TrackingMetricsTracker  — Sliding-window tracking performance metrics
    TrackingMetrics         — Immutable tracking metrics snapshot
    TrackingVisualizer      — OpenCV visualization overlay for tracks
    KalmanBoxTracker        — 8-state Kalman Filter for bounding box estimation
    TrackInternal           — Mutable per-track state
"""

from __future__ import annotations

import logging

from app.tracking.botsort import BoTSortTracker
from app.tracking.buffer import LatestTrackingBuffer
from app.tracking.bytetrack import ByteTrackTracker
from app.tracking.kalman import KalmanBoxTracker
from app.tracking.metrics import TrackingMetrics, TrackingMetricsTracker
from app.tracking.track import TrackInternal
from app.tracking.visualization import TrackingVisualizer
from app.tracking.worker import TrackerWorker

logger = logging.getLogger(__name__)

__all__ = [
    "ByteTrackTracker",
    "BoTSortTracker",
    "TrackerWorker",
    "LatestTrackingBuffer",
    "TrackingMetricsTracker",
    "TrackingMetrics",
    "TrackingVisualizer",
    "KalmanBoxTracker",
    "TrackInternal",
]


def _register_tracking_providers() -> None:
    """Register tracking providers with the factory registry.

    Called at import time.
    """
    try:
        from app.config.schema import TrackingConfig
        from app.factory.registry import ProviderRegistry

        def _bytetrack_factory(config: TrackingConfig | None = None) -> ByteTrackTracker:
            return ByteTrackTracker(config)

        def _botsort_factory(config: TrackingConfig | None = None) -> BoTSortTracker:
            return BoTSortTracker(config)

        ProviderRegistry.register("tracker", "bytetrack", _bytetrack_factory)
        ProviderRegistry.register("tracker", "botsort", _botsort_factory)
        logger.debug("Registered tracking providers: 'bytetrack', 'botsort'")
    except Exception as exc:
        logger.warning("Failed to register tracking providers: %s", exc)


_register_tracking_providers()
