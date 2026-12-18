"""MiniFASNet V2 ONNX Passive Presentation Attack Detection provider.

Implements the ``LivenessSignalProvider`` interface using the MiniFASNet V2
architecture for single-frame face anti-spoofing. The model classifies
face crops into three categories: print attack, bona fide (live), and
replay attack.

Security principle: fail-closed. If the model is unavailable or inference
fails, the provider returns UNCERTAIN — never LIVE.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import numpy as np

from app.config.schema import PassiveLivenessConfig
from app.core.contracts import (
    FaceDetection,
    FaceQuality,
    Frame,
    LivenessSignal,
)
from app.core.interfaces import LivenessSignalProvider
from app.core.types import AttackType, SignalName
from app.liveness.crop import extract_scaled_face_crop

logger = logging.getLogger(__name__)

# MiniFASNet V2 output indices
_IDX_SPOOF_PRINT = 0
_IDX_LIVE = 1
_IDX_SPOOF_REPLAY = 2


def _softmax(logits: np.ndarray) -> np.ndarray:
    """Compute numerically stable softmax."""
    x = logits - np.max(logits)
    exp_x = np.exp(x)
    return exp_x / np.sum(exp_x)


class MiniFASNetPadProvider(LivenessSignalProvider):
    """MiniFASNet V2 passive PAD signal provider.

    Uses a pretrained ONNX model to classify face crops as
    live, print-spoof, or replay-spoof.

    If the model cannot be loaded (file missing, ONNX Runtime error),
    the provider enters a degraded mode where all evaluations return
    UNCERTAIN signals — the fail-closed security guarantee.

    Attributes:
        _config: Passive liveness configuration.
        _session: ONNX Runtime inference session (None if unavailable).
        _model_available: Whether the model was loaded successfully.
        _input_name: Name of the ONNX model input tensor.
    """

    # Known model filenames to search for
    _MODEL_FILENAMES = [
        "2.7_80x80_MiniFASNetV2.onnx",
        "MiniFASNetV2.onnx",
        "minifasnet_v2.onnx",
        "anti_spoof_model.onnx",
    ]

    def __init__(self, config: Optional[PassiveLivenessConfig] = None) -> None:
        self._config = config or PassiveLivenessConfig()
        self._session = None
        self._model_available = False
        self._input_name: str = ""
        self._live_threshold = self._config.threshold
        self._spoof_threshold = self._config.spoof_threshold

    def initialize(self) -> None:
        """Load the ONNX model.

        Searches for the model file in the configured directory.
        If not found, logs a warning and enters degraded mode.
        """
        if not self._config.enabled:
            logger.info("MiniFASNet PAD provider is disabled by configuration")
            return

        model_dir = Path(self._config.model_path)
        model_path = self._find_model_file(model_dir)

        if model_path is None:
            logger.warning(
                "MiniFASNet ONNX model not found in '%s'. "
                "PAD provider will return UNCERTAIN for all faces. "
                "Run 'python scripts/download_pad_model.py' to download the model.",
                model_dir,
            )
            self._model_available = False
            return

        try:
            import onnxruntime as ort

            # Configure session options
            sess_options = ort.SessionOptions()
            sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            sess_options.intra_op_num_threads = 1
            sess_options.log_severity_level = 3  # Suppress ONNX Runtime warnings

            # Select execution provider
            providers = ["CPUExecutionProvider"]
            if self._config.device.lower() == "cuda":
                providers.insert(0, "CUDAExecutionProvider")

            self._session = ort.InferenceSession(
                str(model_path),
                sess_options=sess_options,
                providers=providers,
            )
            self._input_name = self._session.get_inputs()[0].name
            self._model_available = True

            logger.info(
                "MiniFASNet PAD provider initialized: model=%s, input=%s, device=%s",
                model_path.name,
                self._input_name,
                self._config.device,
            )

        except Exception as exc:
            logger.error(
                "Failed to load MiniFASNet ONNX model from '%s': %s. "
                "PAD provider will return UNCERTAIN for all faces.",
                model_path,
                exc,
            )
            self._session = None
            self._model_available = False

    def evaluate(
        self,
        face: FaceDetection,
        frame: Frame,
        quality: FaceQuality,
        history: Optional[list[FaceDetection]] = None,
    ) -> LivenessSignal:
        """Evaluate passive liveness for a single face.

        Args:
            face: Detected face with bounding box.
            frame: Source frame image.
            quality: Quality assessment (used for pre-filtering).
            history: Optional temporal history (unused in passive PAD).

        Returns:
            LivenessSignal with PAD classification.
        """
        # --- Guard: provider disabled ---
        if not self._config.enabled:
            return self._uncertain_signal("Provider disabled")

        # --- Guard: model not available (fail-closed) ---
        if not self._model_available or self._session is None:
            return self._uncertain_signal("Model unavailable")

        # --- Guard: quality check ---
        if not quality.is_usable:
            return self._uncertain_signal("Face quality insufficient")

        # --- Extract crop ---
        crop = extract_scaled_face_crop(
            frame_image=frame.image,
            face_bbox=face.bbox,
            scale=self._config.crop_scale,
            output_size=self._config.input_size,
        )
        if crop is None:
            return self._uncertain_signal("Face crop extraction failed")

        # --- Inference ---
        try:
            input_tensor = self._preprocess(crop)
            outputs = self._session.run(None, {self._input_name: input_tensor})
            logits = outputs[0][0]  # Shape: (3,)
            probs = _softmax(logits)

            live_score = float(probs[_IDX_LIVE])
            spoof_print_score = float(probs[_IDX_SPOOF_PRINT])
            spoof_replay_score = float(probs[_IDX_SPOOF_REPLAY])

            logger.debug(
                "MiniFASNet raw logits=[%.3f, %.3f, %.3f] -> probs=[print:%.4f, live:%.4f, replay:%.4f]",
                float(logits[0]), float(logits[1]), float(logits[2]),
                spoof_print_score, live_score, spoof_replay_score,
            )

            return self._classify(
                live_score=live_score,
                spoof_print_score=spoof_print_score,
                spoof_replay_score=spoof_replay_score,
                raw_logits=[float(x) for x in logits],
            )

        except Exception as exc:
            logger.warning("MiniFASNet inference failed: %s", exc)
            return self._uncertain_signal(f"Inference error: {exc}")

    def shutdown(self) -> None:
        """Release ONNX session resources."""
        self._session = None
        self._model_available = False
        logger.info("MiniFASNet PAD provider shut down")

    @property
    def signal_name(self) -> str:
        """Signal provider identifier."""
        return SignalName.PASSIVE_PAD.value

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _find_model_file(self, model_dir: Path) -> Optional[Path]:
        """Search for a known ONNX model file in the given directory."""
        if not model_dir.exists():
            return None
        for filename in self._MODEL_FILENAMES:
            candidate = model_dir / filename
            if candidate.is_file():
                return candidate
        # Also search for any .onnx file as a fallback
        onnx_files = list(model_dir.glob("*.onnx"))
        if onnx_files:
            return onnx_files[0]
        return None

    def _preprocess(self, crop: np.ndarray) -> np.ndarray:
        """Preprocess crop for MiniFASNet V2 inference.

        Converts BGR crop to unnormalized float32 NCHW tensor in [0.0, 255.0] range.
        Note: The upstream Silent-Face-Anti-Spoofing model was trained on unnormalized
        float32 pixels (functional.py: to_tensor returns img.float() without div(255)).
        """
        # BGR crop: (H, W, 3), uint8 -> float32 [0.0, 255.0]
        tensor = crop.astype(np.float32)
        # HWC → CHW
        tensor = tensor.transpose((2, 0, 1))
        # Add batch dimension → (1, 3, H, W)
        tensor = np.expand_dims(tensor, axis=0)
        return tensor

    def _classify(
        self,
        live_score: float,
        spoof_print_score: float,
        spoof_replay_score: float,
        raw_logits: Optional[list[float]] = None,
    ) -> LivenessSignal:
        """Classify the softmax output into a LivenessSignal."""
        # Confidence = distance from decision boundary (0.5)
        confidence = min(1.0, abs(live_score - 0.5) * 2.0)

        meta = {
            "live_prob": live_score,
            "print_prob": spoof_print_score,
            "replay_prob": spoof_replay_score,
            "raw_logits": raw_logits or [],
            "model_name": "MiniFASNetV2",
            "model_version": "2.0.0",
        }

        if live_score >= self._live_threshold:
            return LivenessSignal(
                signal_name=SignalName.PASSIVE_PAD,
                score=live_score,
                confidence=confidence,
                is_live=True,
                attack_type=AttackType.NONE,
                metadata=meta,
            )
        elif live_score <= self._spoof_threshold:
            # Determine attack type from probabilities
            if spoof_print_score >= spoof_replay_score:
                attack = AttackType.PRINT
            else:
                attack = AttackType.REPLAY
            return LivenessSignal(
                signal_name=SignalName.PASSIVE_PAD,
                score=live_score,
                confidence=confidence,
                is_live=False,
                attack_type=attack,
                metadata=meta,
            )
        else:
            # Uncertainty zone: fail-closed
            meta["reason"] = "Score in uncertainty zone"
            return LivenessSignal(
                signal_name=SignalName.PASSIVE_PAD,
                score=live_score,
                confidence=confidence,
                is_live=None,  # Explicitly uncertain
                attack_type=AttackType.NONE,
                metadata=meta,
            )

    def _uncertain_signal(self, reason: str) -> LivenessSignal:
        """Create an UNCERTAIN signal for fail-closed responses."""
        return LivenessSignal(
            signal_name=SignalName.PASSIVE_PAD,
            score=0.5,
            confidence=0.0,
            is_live=None,
            attack_type=AttackType.NONE,
            metadata={
                "reason": reason,
                "model_name": "MiniFASNetV2",
                "model_version": "2.0.0",
                "raw_logits": [],
                "live_prob": 0.5,
                "print_prob": 0.25,
                "replay_prob": 0.25,
            },
        )
