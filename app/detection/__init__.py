"""Phase 2 — Person Detection subsystem.

Exports the public API for the detection module and registers the
YoloPersonDetector provider with the factory registry.

Public API:
    YoloPersonDetector  — YOLO-backed PersonDetector implementation
    DetectionWorker     — Background detection thread
    LatestDetectionBuffer — Single-slot thread-safe result buffer
    DetectionMetricsTracker — Sliding-window performance metrics
    DetectionMetrics    — Immutable metrics snapshot
"""

from __future__ import annotations

import logging

from app.detection.buffer import LatestDetectionBuffer
from app.detection.metrics import DetectionMetrics, DetectionMetricsTracker
from app.detection.worker import DetectionWorker
from app.detection.yolo_detector import YoloPersonDetector

logger = logging.getLogger(__name__)

__all__ = [
    "YoloPersonDetector",
    "DetectionWorker",
    "LatestDetectionBuffer",
    "DetectionMetricsTracker",
    "DetectionMetrics",
]


def _register_detection_providers() -> None:
    """Register detection providers with the factory registry.

    Called at import time. Safe to call multiple times (registry is idempotent).
    """
    try:
        from app.config.schema import DetectionConfig
        from app.factory.registry import ProviderRegistry

        def _yolo_factory(config: DetectionConfig) -> YoloPersonDetector:
            return YoloPersonDetector(config)

        ProviderRegistry.register("detection", "yolo", _yolo_factory)
        logger.debug("Registered detection provider: 'yolo' -> YoloPersonDetector")
    except Exception as exc:
        logger.warning("Failed to register detection providers: %s", exc)


_register_detection_providers()
