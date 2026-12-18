"""YOLO-based person detector implementation.

Wraps the ``ultralytics`` YOLO model to implement the ``PersonDetector``
interface. Supports any Ultralytics YOLO model (YOLOv8n/s/m, YOLO11n/s, etc.)
configured via ``DetectionConfig.model``.

Design decisions:
- Model is NOT loaded in __init__ (respects lifecycle: initialize/detect/shutdown).
- Only class 0 (COCO 'person') detections are returned, regardless of config.
- ``detect()`` returns ``list[PersonDetection]`` — no tracking IDs, no frame metadata.
- ``detect_with_result()`` wraps detect() and returns a fully-typed ``DetectionResult``.
- Inference is synchronous. Threading is handled by ``DetectionWorker``.
"""

from __future__ import annotations

import logging
import time
from typing import TYPE_CHECKING, Optional

import numpy as np

from app.config.schema import DetectionConfig
from app.core.contracts import BoundingBox, DetectionResult, Frame, PersonDetection
from app.core.interfaces import PersonDetector
from app.core.types import DetectionClass

if TYPE_CHECKING:
    pass  # ultralytics imported lazily inside initialize()

logger = logging.getLogger(__name__)


class YoloPersonDetector(PersonDetector):
    """Person detector backed by an Ultralytics YOLO model.

    Implements ``PersonDetector`` from Phase 0 architecture. Loads the
    configured YOLO model on ``initialize()`` and releases it on ``shutdown()``.

    Typical usage::

        detector = YoloPersonDetector(config)
        detector.initialize()          # loads model, runs warmup inferences
        detections = detector.detect(frame)        # returns list[PersonDetection]
        result = detector.detect_with_result(frame) # returns DetectionResult
        detector.shutdown()            # releases model from memory

    Args:
        config: DetectionConfig with model name, thresholds, device, etc.
    """

    def __init__(self, config: DetectionConfig) -> None:
        self._config = config
        self._model: Optional[object] = None  # ultralytics.YOLO instance
        self._initialized = False

    # ------------------------------------------------------------------
    # PersonDetector interface
    # ------------------------------------------------------------------

    def initialize(self) -> None:
        """Load the YOLO model and run warm-up inferences.

        Downloads the model automatically on first run if not cached locally.

        Raises:
            RuntimeError: If the model fails to load.
        """
        if self._initialized:
            logger.warning("YoloPersonDetector.initialize() called while already initialized")
            return

        logger.info(
            "Loading YOLO model '%s' on device '%s'...",
            self._config.model,
            self._config.device,
        )

        try:
            # Lazy import — ultralytics not required at module load time
            from ultralytics import YOLO  # type: ignore[import-untyped]

            self._model = YOLO(self._config.model)

            # Move to requested device (auto/cpu/cuda:0)
            device = self._config.device
            if device == "auto":
                # ultralytics handles device selection automatically
                pass
            else:
                # Pass device string directly to predict; store for later use
                pass

            logger.info(
                "YOLO model '%s' loaded. Running %d warm-up inference(s)...",
                self._config.model,
                self._config.warmup_frames,
            )

            # Warm-up: run dummy inference(s) to trigger JIT compilation / CUDA init
            if self._config.warmup_frames > 0:
                dummy = np.zeros(
                    (self._config.input_size, self._config.input_size, 3), dtype=np.uint8
                )
                for _ in range(self._config.warmup_frames):
                    self._model.predict(  # type: ignore[union-attr]
                        dummy,
                        conf=self._config.confidence_threshold,
                        iou=self._config.iou_threshold,
                        classes=[DetectionClass.PERSON],
                        imgsz=self._config.input_size,
                        verbose=False,
                        device=self._config.device if self._config.device != "auto" else None,
                    )

            self._initialized = True
            logger.info(
                "YoloPersonDetector initialized (model=%s, device=%s, conf=%.2f, iou=%.2f)",
                self._config.model,
                self._config.device,
                self._config.confidence_threshold,
                self._config.iou_threshold,
            )

        except Exception as exc:
            self._model = None
            self._initialized = False
            raise RuntimeError(
                f"Failed to load YOLO model '{self._config.model}': {exc}"
            ) from exc

    def detect(self, frame: Frame) -> list[PersonDetection]:
        """Detect persons in a frame.

        Args:
            frame: The input Frame from Phase 1 camera engine.

        Returns:
            List of ``PersonDetection`` objects, possibly empty.
            Each detection contains only ``bbox`` and ``confidence``.
            No tracking IDs. No persistent state modified.

        Raises:
            RuntimeError: If called before ``initialize()``.
        """
        if not self._initialized or self._model is None:
            raise RuntimeError(
                "YoloPersonDetector.detect() called before initialize()"
            )

        try:
            device_arg = (
                self._config.device if self._config.device != "auto" else None
            )
            results = self._model.predict(  # type: ignore[union-attr]
                frame.image,
                conf=self._config.confidence_threshold,
                iou=self._config.iou_threshold,
                classes=[DetectionClass.PERSON],
                imgsz=self._config.input_size,
                verbose=False,
                max_det=self._config.max_detections,
                device=device_arg,
            )
        except Exception as exc:
            logger.error("YOLO inference failed: %s", exc)
            return []

        if not results:
            return []

        detections: list[PersonDetection] = []
        result = results[0]  # single image, single result

        try:
            boxes = result.boxes
            if boxes is None or len(boxes) == 0:
                return []

            # boxes.xyxy: Tensor shape (N, 4) — absolute pixel coords [x1, y1, x2, y2]
            # boxes.conf: Tensor shape (N,)
            # boxes.cls:  Tensor shape (N,)
            xyxy = boxes.xyxy.cpu().numpy()
            confs = boxes.conf.cpu().numpy()
            classes = boxes.cls.cpu().numpy().astype(int)

            for i in range(len(xyxy)):
                cls = classes[i]
                if cls != DetectionClass.PERSON:
                    # Defensive filter — classes=[0] passed to predict but double-check
                    continue

                x1, y1, x2, y2 = float(xyxy[i][0]), float(xyxy[i][1]), float(xyxy[i][2]), float(xyxy[i][3])
                conf = float(confs[i])

                # Clamp coordinates to frame bounds
                h, w = frame.image.shape[:2]
                x1 = max(0.0, min(x1, float(w)))
                y1 = max(0.0, min(y1, float(h)))
                x2 = max(0.0, min(x2, float(w)))
                y2 = max(0.0, min(y2, float(h)))

                # Skip degenerate boxes
                if x2 <= x1 or y2 <= y1:
                    continue

                detections.append(
                    PersonDetection(
                        bbox=BoundingBox(x1=x1, y1=y1, x2=x2, y2=y2),
                        confidence=conf,
                        class_id=int(DetectionClass.PERSON),
                    )
                )

        except Exception as exc:
            logger.error("Error parsing YOLO results: %s", exc)
            return []

        return detections

    def detect_with_result(self, frame: Frame) -> DetectionResult:
        """Run detection and return a fully-typed DetectionResult.

        Propagates ``frame_id``, ``timestamp``, and ``source_id`` from the
        input Frame so Phase 3 can correlate results to frames.

        Args:
            frame: The input Frame.

        Returns:
            DetectionResult with metadata propagated from frame.
        """
        t0 = time.perf_counter()
        detections = self.detect(frame)
        inference_ms = (time.perf_counter() - t0) * 1000.0

        return DetectionResult.from_frame(
            frame=frame,
            detections=detections,
            inference_ms=inference_ms,
            model_name=self.model_name,
        )

    def shutdown(self) -> None:
        """Release the YOLO model from memory."""
        if self._model is not None:
            try:
                del self._model
            except Exception as exc:
                logger.warning("Error releasing YOLO model: %s", exc)
            finally:
                self._model = None

        self._initialized = False
        logger.info("YoloPersonDetector shut down (model=%s)", self._config.model)

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def model_name(self) -> str:
        """Name identifier for the underlying model."""
        return f"yolo/{self._config.model}"

    @property
    def is_initialized(self) -> bool:
        """Whether the model is loaded and ready for inference."""
        return self._initialized

    @property
    def config(self) -> DetectionConfig:
        """The DetectionConfig used by this detector."""
        return self._config
