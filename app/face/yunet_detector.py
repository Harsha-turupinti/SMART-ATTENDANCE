"""OpenCV YuNet Face Detector implementation.

Uses cv2.FaceDetectorYN (Apache 2.0 licensed) for zero-dependency,
permissive deployments with 5-point facial landmark output.
"""

from __future__ import annotations

import logging
import os
import time
from typing import Optional

import cv2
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

logger = logging.getLogger("smart_attendance.face.yunet")


class YunetFaceDetector(FaceDetector):
    """OpenCV FaceDetectorYN implementation."""

    def __init__(self, config: Optional[FaceDetectorConfig] = None) -> None:
        self._config = config or FaceDetectorConfig(provider="yunet")
        self._detector: Optional[cv2.FaceDetectorYN] = None
        self._initialized = False

    @property
    def model_name(self) -> str:
        return f"YuNet ({self._config.model})"

    @property
    def is_initialized(self) -> bool:
        return self._initialized

    def initialize(self) -> None:
        """Initialize FaceDetectorYN."""
        if self._initialized:
            return

        model_path = self._resolve_model_path()
        if not os.path.isfile(model_path):
            raise FileNotFoundError(
                f"YuNet ONNX model file not found at '{model_path}'. "
                f"Please place 'face_detection_yunet_2023mar.onnx' in the specified path."
            )

        input_size = tuple(self._config.input_size)
        self._detector = cv2.FaceDetectorYN.create(
            model=model_path,
            config="",
            input_size=input_size,
            score_threshold=self._config.confidence_threshold,
            nms_threshold=self._config.nms_threshold,
            top_k=500,
        )

        self._initialized = True
        logger.info("YunetFaceDetector initialized from %s with input_size=%s", model_path, input_size)

    def _resolve_model_path(self) -> str:
        preferred = self._config.model
        if preferred and preferred != "auto" and os.path.isfile(preferred):
            return preferred

        home = os.path.expanduser("~")
        candidates = [
            os.path.join("models", "face_detection_yunet_2023mar.onnx"),
            os.path.join("weights", "face_detection_yunet_2023mar.onnx"),
            os.path.join(home, ".cache", "opencv", "face_detection_yunet_2023mar.onnx"),
            os.path.join(home, ".insightface", "models", "face_detection_yunet_2023mar.onnx"),
        ]
        for c in candidates:
            if os.path.isfile(c):
                return c
        return preferred or "face_detection_yunet_2023mar.onnx"

    def detect(
        self,
        frame: Frame,
        regions: Optional[list[Track] | list[PersonTrack]] = None,
    ) -> list[FaceDetection]:
        """Detect faces in frame, either within person regions or full frame."""
        if not self._initialized:
            self.initialize()

        if frame.image is None or frame.image.size == 0 or self._detector is None:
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
        """Run detection and produce complete FaceAnalysisResult."""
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
        self._detector = None
        self._initialized = False
        logger.info("YunetFaceDetector shut down.")

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _detect_in_regions(
        self,
        image: np.ndarray,
        regions: list[Track] | list[PersonTrack],
        frame_shape: tuple[int, int],
    ) -> list[FaceDetection]:
        if self._detector is None:
            return []

        detections: list[FaceDetection] = []
        h_frame, w_frame = frame_shape

        for reg in regions:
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

            crop_h, crop_w = crop.shape[:2]
            self._detector.setInputSize((crop_w, crop_h))
            _, raw_faces = self._detector.detect(crop)
            if raw_faces is None or len(raw_faces) == 0:
                continue

            crop_candidates: list[FaceDetection] = []
            for face in raw_faces:
                conf = float(face[14])
                if conf < self._config.confidence_threshold:
                    continue

                x, y, w, h = float(face[0]), float(face[1]), float(face[2]), float(face[3])
                fx1, fy1 = roi_to_frame_coords(x, y, (rx1, ry1), frame_shape)
                fx2, fy2 = roi_to_frame_coords(x + w, y + h, (rx1, ry1), frame_shape)
                fb = clamp_bbox(BoundingBox(x1=fx1, y1=fy1, x2=fx2, y2=fy2), w_frame, h_frame)

                # YuNet landmark order: right eye (viewer's left), left eye (viewer's right), nose, right mouth, left mouth
                kps_coords = [
                    (float(face[4]), float(face[5]), "left_eye"),
                    (float(face[6]), float(face[7]), "right_eye"),
                    (float(face[8]), float(face[9]), "nose"),
                    (float(face[12]), float(face[13]), "left_mouth"),
                    (float(face[10]), float(face[11]), "right_mouth"),
                ]
                landmarks: list[Landmark] = []
                for kpx, kpy, kpname in kps_coords:
                    lx, ly = roi_to_frame_coords(kpx, kpy, (rx1, ry1), frame_shape)
                    landmarks.append(Landmark(x=lx, y=ly, name=kpname, score=conf))

                crop_candidates.append(
                    FaceDetection(
                        bbox=fb,
                        confidence=conf,
                        landmarks=landmarks,
                        track_id=getattr(reg, "track_id", None),
                    )
                )

            best = select_best_face_candidate(crop_candidates, bbox)
            if best is not None:
                detections.append(best)

        if not detections and self._config.full_frame_fallback:
            return self._detect_full_frame(image, frame_shape)

        return detections

    def _detect_full_frame(
        self,
        image: np.ndarray,
        frame_shape: tuple[int, int],
    ) -> list[FaceDetection]:
        if self._detector is None:
            return []

        h_frame, w_frame = frame_shape
        self._detector.setInputSize((w_frame, h_frame))
        _, raw_faces = self._detector.detect(image)
        if raw_faces is None or len(raw_faces) == 0:
            return []

        detections: list[FaceDetection] = []
        for face in raw_faces:
            conf = float(face[14])
            if conf < self._config.confidence_threshold:
                continue

            x, y, w, h = float(face[0]), float(face[1]), float(face[2]), float(face[3])
            fb = clamp_bbox(
                BoundingBox(x1=x, y1=y, x2=x + w, y2=y + h),
                w_frame,
                h_frame,
            )

            kps_coords = [
                (float(face[4]), float(face[5]), "left_eye"),
                (float(face[6]), float(face[7]), "right_eye"),
                (float(face[8]), float(face[9]), "nose"),
                (float(face[12]), float(face[13]), "left_mouth"),
                (float(face[10]), float(face[11]), "right_mouth"),
            ]
            landmarks: list[Landmark] = []
            for kpx, kpy, kpname in kps_coords:
                lx = max(0.0, min(kpx, float(w_frame)))
                ly = max(0.0, min(kpy, float(h_frame)))
                landmarks.append(Landmark(x=lx, y=ly, name=kpname, score=conf))

            detections.append(
                FaceDetection(
                    bbox=fb,
                    confidence=conf,
                    landmarks=landmarks,
                    track_id=None,
                )
            )

        return detections
