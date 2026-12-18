"""Unit tests for MiniFASNet PAD provider (Phase 5)."""

from datetime import datetime, timezone
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from app.config.schema import PassiveLivenessConfig
from app.core.contracts import BoundingBox, FaceDetection, FaceQuality, Frame
from app.core.types import AttackType, FaceQualityLevel, SignalName
from app.liveness.minifasnet_provider import MiniFASNetPadProvider, _softmax


def _make_frame(h: int = 480, w: int = 640) -> Frame:
    """Create a synthetic frame."""
    return Frame(
        image=np.random.randint(0, 256, (h, w, 3), dtype=np.uint8),
        timestamp=datetime.now(timezone.utc),
        sequence_number=1,
        source_id="test",
    )


def _make_face() -> FaceDetection:
    """Create a face detection in center of frame."""
    return FaceDetection(
        bbox=BoundingBox(x1=200, y1=100, x2=280, y2=200),
        confidence=0.95,
        track_id=1,
    )


def _make_quality(usable: bool = True) -> FaceQuality:
    """Create a face quality assessment."""
    return FaceQuality(
        score=0.8 if usable else 0.2,
        level=FaceQualityLevel.GOOD if usable else FaceQualityLevel.UNUSABLE,
        is_usable=usable,
    )


class TestSoftmax:
    """Tests for the softmax helper function."""

    def test_basic_softmax(self):
        logits = np.array([1.0, 2.0, 3.0])
        probs = _softmax(logits)
        assert abs(probs.sum() - 1.0) < 1e-6
        assert probs[2] > probs[1] > probs[0]

    def test_uniform_input(self):
        logits = np.array([0.0, 0.0, 0.0])
        probs = _softmax(logits)
        assert abs(probs.sum() - 1.0) < 1e-6
        for p in probs:
            assert abs(p - 1.0 / 3.0) < 1e-6

    def test_large_values_no_overflow(self):
        logits = np.array([1000.0, 1001.0, 1002.0])
        probs = _softmax(logits)
        assert abs(probs.sum() - 1.0) < 1e-6
        assert not np.any(np.isnan(probs))


class TestMiniFASNetPadProvider:
    """Tests for the MiniFASNet PAD signal provider."""

    def test_disabled_returns_uncertain(self):
        """Disabled provider returns uncertain signal."""
        config = PassiveLivenessConfig(enabled=False)
        provider = MiniFASNetPadProvider(config=config)
        provider.initialize()

        signal = provider.evaluate(_make_face(), _make_frame(), _make_quality())
        assert signal.is_live is None
        assert signal.confidence == 0.0
        assert signal.signal_name == SignalName.PASSIVE_PAD

    def test_model_unavailable_returns_uncertain(self):
        """Provider without model returns uncertain (fail-closed)."""
        config = PassiveLivenessConfig(model_path="nonexistent_dir_xyz")
        provider = MiniFASNetPadProvider(config=config)
        provider.initialize()

        assert not provider._model_available
        signal = provider.evaluate(_make_face(), _make_frame(), _make_quality())
        assert signal.is_live is None
        assert "unavailable" in signal.metadata.get("reason", "").lower()

    def test_unusable_quality_returns_uncertain(self):
        """Unusable face quality returns uncertain."""
        config = PassiveLivenessConfig(model_path="nonexistent_dir_xyz")
        provider = MiniFASNetPadProvider(config=config)
        provider._model_available = True  # Pretend model is available
        provider._session = MagicMock()  # Mock session

        quality = _make_quality(usable=False)
        signal = provider.evaluate(_make_face(), _make_frame(), quality)
        assert signal.is_live is None

    def test_signal_name_is_passive_pad(self):
        provider = MiniFASNetPadProvider()
        assert provider.signal_name == SignalName.PASSIVE_PAD.value

    def test_classify_live(self):
        """High live score classifies as live."""
        provider = MiniFASNetPadProvider()
        signal = provider._classify(
            live_score=0.85,
            spoof_print_score=0.10,
            spoof_replay_score=0.05,
        )
        assert signal.is_live is True
        assert signal.score == 0.85
        assert signal.attack_type == AttackType.NONE

    def test_classify_spoof_print(self):
        """Low live score with print > replay classifies as print spoof."""
        provider = MiniFASNetPadProvider()
        signal = provider._classify(
            live_score=0.10,
            spoof_print_score=0.70,
            spoof_replay_score=0.20,
        )
        assert signal.is_live is False
        assert signal.attack_type == AttackType.PRINT

    def test_classify_spoof_replay(self):
        """Low live score with replay > print classifies as replay spoof."""
        provider = MiniFASNetPadProvider()
        signal = provider._classify(
            live_score=0.15,
            spoof_print_score=0.25,
            spoof_replay_score=0.60,
        )
        assert signal.is_live is False
        assert signal.attack_type == AttackType.REPLAY

    def test_classify_uncertain_zone(self):
        """Score in uncertainty zone returns uncertain."""
        provider = MiniFASNetPadProvider()
        signal = provider._classify(
            live_score=0.50,
            spoof_print_score=0.25,
            spoof_replay_score=0.25,
        )
        assert signal.is_live is None  # Uncertain
        assert signal.attack_type == AttackType.NONE

    def test_shutdown_clears_state(self):
        """Shutdown releases model state."""
        provider = MiniFASNetPadProvider()
        provider._model_available = True
        provider._session = MagicMock()

        provider.shutdown()
        assert provider._session is None
        assert provider._model_available is False

    def test_preprocess_shape(self):
        """Preprocessing produces correct NCHW tensor."""
        provider = MiniFASNetPadProvider()
        crop = np.random.randint(0, 256, (80, 80, 3), dtype=np.uint8)
        tensor = provider._preprocess(crop)
        assert tensor.shape == (1, 3, 80, 80)
        assert tensor.dtype == np.float32
        assert tensor.min() >= 0.0
        assert tensor.max() <= 255.0

    def test_metadata_contains_probabilities(self):
        """Classification metadata includes all three probabilities."""
        provider = MiniFASNetPadProvider()
        signal = provider._classify(0.85, 0.10, 0.05)
        assert "live_prob" in signal.metadata
        assert "print_prob" in signal.metadata
        assert "replay_prob" in signal.metadata
