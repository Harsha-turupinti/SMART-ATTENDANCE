"""Face detection and face quality assessment subsystem (Phase 4).

Exports:
- Detectors: ScrfdFaceDetector, YunetFaceDetector
- Quality: DefaultFaceQualityAnalyzer
- PnP / Pose: estimate_head_pose, classify_pose
- ROI: extract_person_roi, roi_to_frame_coords, landmarks_to_frame_coords, select_best_face_candidate
- Buffer: LatestFaceBuffer
- Scheduling: FaceProcessingScheduler, TrackFaceCache
- Worker: FaceWorker
- Metrics: FaceMetrics, FaceMetricsTracker
- Visualization: FaceVisualizer
"""

from __future__ import annotations

import logging

from app.face.buffer import LatestFaceBuffer
from app.face.metrics import FaceMetrics, FaceMetricsTracker
from app.face.pose import classify_pose, estimate_head_pose
from app.face.quality import DefaultFaceQualityAnalyzer
from app.face.roi import (
    clamp_bbox,
    extract_person_roi,
    landmarks_to_frame_coords,
    roi_to_frame_coords,
    select_best_face_candidate,
)
from app.face.scheduler import FaceProcessingScheduler, TrackFaceCache
from app.face.scrfd_detector import ScrfdFaceDetector
from app.face.types import (
    BlurState,
    ExposureState,
    FaceProcessingStatus,
    FaceQualityLevel,
    PoseState,
)
from app.face.visualization import FaceVisualizer
from app.face.worker import FaceWorker
from app.face.yunet_detector import YunetFaceDetector

logger = logging.getLogger(__name__)

__all__ = [
    "LatestFaceBuffer",
    "FaceMetrics",
    "FaceMetricsTracker",
    "estimate_head_pose",
    "classify_pose",
    "DefaultFaceQualityAnalyzer",
    "clamp_bbox",
    "extract_person_roi",
    "landmarks_to_frame_coords",
    "roi_to_frame_coords",
    "select_best_face_candidate",
    "FaceProcessingScheduler",
    "TrackFaceCache",
    "ScrfdFaceDetector",
    "YunetFaceDetector",
    "FaceVisualizer",
    "FaceWorker",
    "BlurState",
    "ExposureState",
    "FaceProcessingStatus",
    "FaceQualityLevel",
    "PoseState",
    "register_face_providers",
]


def register_face_providers() -> None:
    """Register face providers with the factory registry.

    Called at import time. Safe to call multiple times (registry is idempotent).
    """
    try:
        from app.factory.registry import ProviderRegistry

        ProviderRegistry.register("face_detector", "scrfd", ScrfdFaceDetector)
        ProviderRegistry.register("face_detector", "yunet", YunetFaceDetector)
        ProviderRegistry.register("face_quality", "default", DefaultFaceQualityAnalyzer)
        logger.debug("Registered face providers: 'scrfd', 'yunet', 'default'")
    except Exception as exc:
        logger.warning("Failed to register face providers: %s", exc)


register_face_providers()
