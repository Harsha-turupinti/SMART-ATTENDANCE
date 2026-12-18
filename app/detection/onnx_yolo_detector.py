"""ONNX Runtime-based YOLO person detector.

Drop-in replacement for YoloPersonDetector that uses onnxruntime instead
of PyTorch/ultralytics.  Loads a pre-exported YOLOv8 ONNX model and
performs NMS in pure NumPy.

This avoids the torch.dll dependency entirely.
"""

from __future__ import annotations

import logging
import time
from typing import Optional

import cv2
import numpy as np

from app.config.schema import DetectionConfig
from app.core.contracts import BoundingBox, DetectionResult, Frame, PersonDetection
from app.core.interfaces import PersonDetector
from app.core.types import DetectionClass

logger = logging.getLogger(__name__)

# COCO class 0 = person
_PERSON_CLASS = int(DetectionClass.PERSON)


def _xywh_to_xyxy(xywh: np.ndarray) -> np.ndarray:
    """Convert (cx, cy, w, h) to (x1, y1, x2, y2)."""
    xyxy = np.empty_like(xywh)
    xyxy[:, 0] = xywh[:, 0] - xywh[:, 2] / 2  # x1
    xyxy[:, 1] = xywh[:, 1] - xywh[:, 3] / 2  # y1
    xyxy[:, 2] = xywh[:, 0] + xywh[:, 2] / 2  # x2
    xyxy[:, 3] = xywh[:, 1] + xywh[:, 3] / 2  # y2
    return xyxy


def _nms(boxes: np.ndarray, scores: np.ndarray, iou_thresh: float) -> list[int]:
    """Non-maximum suppression (pure NumPy)."""
    x1 = boxes[:, 0]
    y1 = boxes[:, 1]
    x2 = boxes[:, 2]
    y2 = boxes[:, 3]
    areas = (x2 - x1) * (y2 - y1)
    order = scores.argsort()[::-1]

    keep: list[int] = []
    while order.size > 0:
        i = order[0]
        keep.append(int(i))
        if order.size == 1:
            break
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        iou = inter / (areas[i] + areas[order[1:]] - inter + 1e-7)
        inds = np.where(iou <= iou_thresh)[0]
        order = order[inds + 1]

    return keep


class OnnxYoloPersonDetector(PersonDetector):
    """Person detector backed by a YOLOv8 ONNX model via onnxruntime.

    Implements ``PersonDetector`` from Phase 0 architecture.
    No PyTorch dependency — uses onnxruntime + NumPy only.

    Args:
        config: DetectionConfig with model name, thresholds, etc.
    """

    def __init__(self, config: DetectionConfig) -> None:
        self._config = config
        self._session = None
        self._input_name: str = ""
        self._output_names: list[str] = []
        self._input_size: int = 640
        self._initialized = False

    def initialize(self) -> None:
        if self._initialized:
            return

        import onnxruntime as ort

        # Resolve model path — prefer ONNX version
        model_path = self._config.model
        if model_path.endswith(".pt"):
            # Try ONNX equivalent in models/ directory
            onnx_path = model_path.replace(".pt", ".onnx")
            import os
            candidates = [
                onnx_path,
                os.path.join("models", os.path.basename(onnx_path)),
            ]
            for c in candidates:
                if os.path.isfile(c):
                    model_path = c
                    break
            else:
                raise RuntimeError(
                    f"ONNX model not found. Tried: {candidates}. "
                    f"Please place yolov8n.onnx in the models/ directory."
                )

        logger.info("Loading YOLO ONNX model '%s' via onnxruntime...", model_path)

        providers = ["CPUExecutionProvider"]
        avail = ort.get_available_providers()
        if "CUDAExecutionProvider" in avail:
            providers.insert(0, "CUDAExecutionProvider")

        self._session = ort.InferenceSession(model_path, providers=providers)

        inp = self._session.get_inputs()[0]
        self._input_name = inp.name
        self._input_size = inp.shape[2] if inp.shape and len(inp.shape) >= 3 else 640
        self._output_names = [o.name for o in self._session.get_outputs()]

        # Warmup
        if self._config.warmup_frames > 0:
            dummy = np.zeros((1, 3, self._input_size, self._input_size), dtype=np.float32)
            for _ in range(self._config.warmup_frames):
                self._session.run(self._output_names, {self._input_name: dummy})

        self._initialized = True
        logger.info(
            "OnnxYoloPersonDetector initialized (model=%s, input=%dx%d, conf=%.2f, iou=%.2f)",
            model_path, self._input_size, self._input_size,
            self._config.confidence_threshold, self._config.iou_threshold,
        )

    def detect(self, frame: Frame) -> list[PersonDetection]:
        if not self._initialized or self._session is None:
            raise RuntimeError("OnnxYoloPersonDetector.detect() called before initialize()")

        img = frame.image
        h_orig, w_orig = img.shape[:2]

        # Preprocess: letterbox resize + normalize
        blob, ratio, (pad_w, pad_h) = self._preprocess(img)

        # Inference
        try:
            outputs = self._session.run(self._output_names, {self._input_name: blob})
        except Exception as exc:
            logger.error("ONNX YOLO inference failed: %s", exc)
            return []

        # Postprocess
        return self._postprocess(outputs[0], ratio, pad_w, pad_h, w_orig, h_orig)

    def detect_with_result(self, frame: Frame) -> DetectionResult:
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
        self._session = None
        self._initialized = False
        logger.info("OnnxYoloPersonDetector shut down")

    @property
    def model_name(self) -> str:
        return f"yolo-onnx/{self._config.model}"

    @property
    def is_initialized(self) -> bool:
        return self._initialized

    @property
    def config(self) -> DetectionConfig:
        return self._config

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _preprocess(
        self, img: np.ndarray,
    ) -> tuple[np.ndarray, float, tuple[float, float]]:
        """Letterbox resize + normalize to NCHW float32."""
        h, w = img.shape[:2]
        size = self._input_size

        # Compute scale
        scale = min(size / h, size / w)
        new_w, new_h = int(w * scale), int(h * scale)
        pad_w = (size - new_w) / 2.0
        pad_h = (size - new_h) / 2.0

        # Resize
        resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

        # Pad
        top = int(round(pad_h - 0.1))
        bottom = int(round(pad_h + 0.1))
        left = int(round(pad_w - 0.1))
        right = int(round(pad_w + 0.1))
        padded = cv2.copyMakeBorder(
            resized, top, bottom, left, right,
            cv2.BORDER_CONSTANT, value=(114, 114, 114),
        )

        # BGR → RGB, HWC → CHW, normalize
        blob = padded[:, :, ::-1].astype(np.float32) / 255.0
        blob = np.transpose(blob, (2, 0, 1))
        blob = np.expand_dims(blob, axis=0)
        blob = np.ascontiguousarray(blob)

        return blob, scale, (pad_w, pad_h)

    def _postprocess(
        self,
        output: np.ndarray,
        scale: float,
        pad_w: float,
        pad_h: float,
        orig_w: int,
        orig_h: int,
    ) -> list[PersonDetection]:
        """Parse YOLOv8 ONNX output → list of PersonDetection.

        YOLOv8 output shape: [1, 84, N] where 84 = 4 (xywh) + 80 (class scores).
        """
        # output shape: (1, 84, N) → transpose to (N, 84)
        if output.ndim == 3:
            output = output[0]  # (84, N)
        preds = output.T  # (N, 84)

        # Split: first 4 cols = xywh, remaining = class scores
        boxes_xywh = preds[:, :4]
        class_scores = preds[:, 4:]

        # Person class (COCO class 0) scores
        if class_scores.shape[1] > _PERSON_CLASS:
            person_scores = class_scores[:, _PERSON_CLASS]
        else:
            return []

        # Filter by confidence
        conf_thresh = self._config.confidence_threshold
        mask = person_scores >= conf_thresh
        if not mask.any():
            return []

        boxes_xywh = boxes_xywh[mask]
        scores = person_scores[mask]

        # Convert xywh → xyxy
        boxes_xyxy = _xywh_to_xyxy(boxes_xywh)

        # NMS
        keep = _nms(boxes_xyxy, scores, self._config.iou_threshold)
        if not keep:
            return []

        # Limit detections
        max_det = self._config.max_detections
        keep = keep[:max_det]

        detections: list[PersonDetection] = []
        for idx in keep:
            x1, y1, x2, y2 = boxes_xyxy[idx]
            conf = float(scores[idx])

            # Undo letterbox: subtract padding, then divide by scale
            x1 = (x1 - pad_w) / scale
            y1 = (y1 - pad_h) / scale
            x2 = (x2 - pad_w) / scale
            y2 = (y2 - pad_h) / scale

            # Clamp to original frame
            x1 = max(0.0, min(float(x1), float(orig_w)))
            y1 = max(0.0, min(float(y1), float(orig_h)))
            x2 = max(0.0, min(float(x2), float(orig_w)))
            y2 = max(0.0, min(float(y2), float(orig_h)))

            if x2 <= x1 or y2 <= y1:
                continue

            detections.append(
                PersonDetection(
                    bbox=BoundingBox(x1=x1, y1=y1, x2=x2, y2=y2),
                    confidence=conf,
                    class_id=_PERSON_CLASS,
                )
            )

        return detections
