"""SCRFD Face Detector implementation using InsightFace ONNX runtime.

Provides high-accuracy, lightweight face detection with 5 facial keypoints
(left_eye, right_eye, nose, left_mouth, right_mouth). Supports targeted detection
on person crops (ROI tracking) or full-frame fallback.
"""

from __future__ import annotations

import logging
import os
import time
from typing import Any, Optional

import numpy as np

from app.config.schema import FaceDetectorConfig
from app.core.contracts import (
    BoundingBox,
    FaceAnalysisResult,
    FaceDetection,
    FaceObservation,
    Frame,
    Landmark,
    PersonTrack,
    Track,
)
from app.core.interfaces import FaceDetector
from app.core.types import FaceProcessingStatus
from app.face.roi import (
    clamp_bbox,
    extract_person_roi,
    roi_to_frame_coords,
    select_best_face_candidate,
)

logger = logging.getLogger("smart_attendance.face.scrfd")

LANDMARK_NAMES = ("left_eye", "right_eye", "nose", "left_mouth", "right_mouth")


def _find_scrfd_model_path(preferred: str = "auto") -> Optional[str]:
    """Find SCRFD onnx model path on local system or standard paths."""
    if preferred and preferred != "auto" and os.path.isfile(preferred):
        return preferred

    # Standard insightface cache locations
    home = os.path.expanduser("~")
    candidates = [
        os.path.join(home, ".insightface", "models", "buffalo_sc", "det_500m.onnx"),
        os.path.join(home, ".insightface", "models", "buffalo_l", "det_10g.onnx"),
        os.path.join(home, ".insightface", "models", "buffalo_m", "det_2.5g.onnx"),
        os.path.join(home, ".insightface", "models", "det_500m.onnx"),
    ]
    for c in candidates:
        if os.path.isfile(c):
            return c
    return None


class ScrfdFaceDetector(FaceDetector):
    """InsightFace SCRFD ONNX face detector with 5-point landmark localization."""

    def __init__(self, config: Optional[FaceDetectorConfig] = None) -> None:
        self._config = config or FaceDetectorConfig()
        self._model: Any = None
        self._initialized = False

    @property
    def model_name(self) -> str:
        return f"SCRFD ({self._config.model})"

    @property
    def is_initialized(self) -> bool:
        return self._initialized

    def initialize(self) -> None:
        """Load SCRFD model into memory and warm up."""
        if self._initialized:
            return

        from insightface.model_zoo import get_model

        model_path = _find_scrfd_model_path(self._config.model)
        if model_path is not None:
            logger.info("Loading SCRFD model from cached path: %s", model_path)
            self._model = get_model(model_path)
        else:
            logger.info("Resolving SCRFD model via InsightFace model zoo: %s", self._config.model)
            try:
                self._model = get_model(self._config.model)
            except Exception as err:
                logger.warning("Failed to resolve '%s', falling back to buffalo_sc: %s", self._config.model, err)
                self._model = get_model("buffalo_sc")

        ctx_id = -1 if self._config.device.lower() in ("cpu", "none") else 0
        input_size = tuple(self._config.input_size)
        self._model.prepare(
            ctx_id=ctx_id,
            input_size=input_size,
            det_thresh=self._config.confidence_threshold,
        )

        # Warmup with blank frame
        dummy = np.zeros((input_size[1], input_size[0], 3), dtype=np.uint8)
        self._model.detect(dummy)

        self._initialized = True
        logger.info("ScrfdFaceDetector initialized on device=%s, input_size=%s", self._config.device, input_size)

    def detect(
        self,
        frame: Frame,
        regions: Optional[list[Track] | list[PersonTrack]] = None,
    ) -> list[FaceDetection]:
        """Detect faces in frame, either within person regions or full-frame."""
        if not self._initialized:
            self.initialize()

        if frame.image is None or frame.image.size == 0:
            return []

        h_frame, w_frame = frame.image.shape[:2]

        if regions is not None and len(regions) > 0:
            return self._detect_in_regions(frame.image, regions, (h_frame, w_frame))

        return self._detect_full_frame(frame.image, (h_frame, w_frame))

    def detect_with_result(
        self,
        frame: Frame,
        regions: Optional[list[Track] | list[PersonTrack]] = None,
    ) -> FaceAnalysisResult:
        """Run detection and return typed FaceAnalysisResult with observations and metrics."""
        t0 = time.perf_counter()
        detections = self.detect(frame, regions=regions)
        latency_ms = (time.perf_counter() - t0) * 1000.0

        observations: list[FaceObservation] = []
        for det in detections:
            obs = FaceObservation(
                track_id=det.track_id,
                bbox=det.bbox,
                confidence=det.confidence,
                landmarks=det.landmarks,
                source_frame_id=frame.frame_id,
            )
            observations.append(obs)

        status = FaceProcessingStatus.SUCCESS if observations else (
            FaceProcessingStatus.NO_PERSONS if (regions is not None and len(regions) == 0)
            else FaceProcessingStatus.NO_FACES
        )

        return FaceAnalysisResult(
            frame_id=frame.frame_id,
            timestamp=frame.timestamp,
            faces=detections,
            observations=observations,
            latency_ms=round(latency_ms, 2),
            status=status,
            faces_detected=len(observations),
        )

    def shutdown(self) -> None:
        """Release detector resources."""
        self._model = None
        self._initialized = False
        logger.info("ScrfdFaceDetector shut down.")

    # ------------------------------------------------------------------
    # Internal detection helpers
    # ------------------------------------------------------------------

    def _detect_in_regions(
        self,
        image: np.ndarray,
        regions: list[Track] | list[PersonTrack],
        frame_shape: tuple[int, int],
    ) -> list[FaceDetection]:
        """Run detection targeted on person bounding box crops."""
        if self._model is None:
            return []

        detections: list[FaceDetection] = []
        h_frame, w_frame = frame_shape

        for reg in regions:
            # Check for valid bbox
            bbox = getattr(reg, "bbox", None)
            if bbox is None:
                continue

            crop, (rx1, ry1, rx2, ry2) = extract_person_roi(
                image,
                bbox,
                crop_ratio_y=0.65,
                pad_x=self._config.roi_padding_x,
                pad_y_top=self._config.roi_padding_y_top,
                pad_y_bottom=self._config.roi_padding_y_bottom,
            )
            if crop.size == 0 or crop.shape[0] < 10 or crop.shape[1] < 10:
                continue

            # Detect within crop
            raw_bboxes, raw_kpss = self._model.detect(crop)
            if raw_bboxes is None or len(raw_bboxes) == 0:
                continue

            # Parse crop candidates into frame-space FaceDetections
            crop_candidates: list[FaceDetection] = []
            for i in range(len(raw_bboxes)):
                b = raw_bboxes[i]
                conf = float(b[4])
                if conf < self._config.confidence_threshold:
                    continue

                # Map bbox back to frame
                fx1, fy1 = roi_to_frame_coords(float(b[0]), float(b[1]), (rx1, ry1), frame_shape)
                fx2, fy2 = roi_to_frame_coords(float(b[2]), float(b[3]), (rx1, ry1), frame_shape)
                fb = clamp_bbox(BoundingBox(x1=fx1, y1=fy1, x2=fx2, y2=fy2), w_frame, h_frame)

                # Map 5 landmarks back to frame
                landmarks: list[Landmark] = []
                if raw_kpss is not None and i < len(raw_kpss):
                    kps = raw_kpss[i]
                    for idx, pt in enumerate(kps):
                        lx, ly = roi_to_frame_coords(float(pt[0]), float(pt[1]), (rx1, ry1), frame_shape)
                        name = LANDMARK_NAMES[idx] if idx < len(LANDMARK_NAMES) else f"pt_{idx}"
                        landmarks.append(Landmark(x=lx, y=ly, name=name, score=conf))

                crop_candidates.append(
                    FaceDetection(
                        bbox=fb,
                        confidence=conf,
                        landmarks=landmarks,
                        track_id=getattr(reg, "track_id", None),
                    )
                )

            # Pick best candidate for this person
            best = select_best_face_candidate(crop_candidates, bbox)
            if best is not None:
                detections.append(best)

        # Fallback to full frame if configured and no faces detected in regions
        if not detections and self._config.full_frame_fallback:
            logger.debug("No faces in person regions, executing full-frame fallback")
            return self._detect_full_frame(image, frame_shape)

        return detections

    def _detect_full_frame(
        self,
        image: np.ndarray,
        frame_shape: tuple[int, int],
    ) -> list[FaceDetection]:
        """Run detection on the entire frame."""
        if self._model is None:
            return []

        h_frame, w_frame = frame_shape
        raw_bboxes, raw_kpss = self._model.detect(image)
        if raw_bboxes is None or len(raw_bboxes) == 0:
            return []

        detections: list[FaceDetection] = []
        for i in range(len(raw_bboxes)):
            b = raw_bboxes[i]
            conf = float(b[4])
            if conf < self._config.confidence_threshold:
                continue

            fb = clamp_bbox(
                BoundingBox(x1=float(b[0]), y1=float(b[1]), x2=float(b[2]), y2=float(b[3])),
                w_frame,
                h_frame,
            )

            landmarks: list[Landmark] = []
            if raw_kpss is not None and i < len(raw_kpss):
                kps = raw_kpss[i]
                for idx, pt in enumerate(kps):
                    lx = max(0.0, min(float(pt[0]), float(w_frame)))
                    ly = max(0.0, min(float(pt[1]), float(h_frame)))
                    name = LANDMARK_NAMES[idx] if idx < len(LANDMARK_NAMES) else f"pt_{idx}"
                    landmarks.append(Landmark(x=lx, y=ly, name=name, score=conf))

            detections.append(
                FaceDetection(
                    bbox=fb,
                    confidence=conf,
                    landmarks=landmarks,
                    track_id=None,
                )
            )

        return detections
