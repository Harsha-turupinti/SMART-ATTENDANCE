"""Unit tests for PassivePadAggregator (Phase 5)."""

from datetime import datetime, timezone
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from app.config.schema import LivenessConfig, PassiveLivenessConfig, TextureLivenessConfig
from app.core.contracts import (
    BoundingBox,
    FaceDetection,
    FaceQuality,
    Frame,
    LivenessSignal,
)
from app.core.types import (
    AttackType,
    FaceQualityLevel,
    LivenessState,
    PadDecision,
    SignalName,
)
from app.liveness.aggregator import PassivePadAggregator


def _make_frame() -> Frame:
    return Frame(
        image=np.random.randint(0, 256, (480, 640, 3), dtype=np.uint8),
        timestamp=datetime.now(timezone.utc),
        sequence_number=1,
        source_id="test",
    )


def _make_face() -> FaceDetection:
    return FaceDetection(
        bbox=BoundingBox(x1=200, y1=100, x2=280, y2=200),
        confidence=0.95,
        track_id=1,
    )


def _make_quality(usable: bool = True) -> FaceQuality:
    return FaceQuality(
        score=0.8 if usable else 0.2,
        level=FaceQualityLevel.GOOD if usable else FaceQualityLevel.UNUSABLE,
        is_usable=usable,
    )


def _make_live_signal(name: SignalName = SignalName.PASSIVE_PAD) -> LivenessSignal:
    return LivenessSignal(
        signal_name=name,
        score=0.90,
        confidence=0.80,
        is_live=True,
        attack_type=AttackType.NONE,
    )


def _make_spoof_signal(
    name: SignalName = SignalName.PASSIVE_PAD,
    confidence: float = 0.90,
    attack: AttackType = AttackType.PRINT,
) -> LivenessSignal:
    return LivenessSignal(
        signal_name=name,
        score=0.10,
        confidence=confidence,
        is_live=False,
        attack_type=attack,
    )


def _make_uncertain_signal(name: SignalName = SignalName.PASSIVE_PAD) -> LivenessSignal:
    return LivenessSignal(
        signal_name=name,
        score=0.50,
        confidence=0.10,
        is_live=None,
        attack_type=AttackType.NONE,
    )


class TestPassivePadAggregator:
    """Tests for the PassivePadAggregator."""

    def test_unusable_quality_returns_undetermined(self):
        """Unusable face quality returns UNDETERMINED state."""
        config = LivenessConfig(
            passive=PassiveLivenessConfig(enabled=False),
            texture=TextureLivenessConfig(enabled=False),
        )
        aggregator = PassivePadAggregator(config=config)
        aggregator.initialize()

        result = aggregator.evaluate(_make_face(), _make_frame(), _make_quality(usable=False))
        assert result.state == LivenessState.UNDETERMINED
        assert "quality" in result.reason.lower()

    def test_no_signals_returns_uncertain(self):
        """When both providers are disabled, result is uncertain."""
        config = LivenessConfig(
            passive=PassiveLivenessConfig(enabled=False),
            texture=TextureLivenessConfig(enabled=False),
        )
        aggregator = PassivePadAggregator(config=config)
        aggregator.initialize()

        result = aggregator.evaluate(_make_face(), _make_frame(), _make_quality())
        assert result.state == LivenessState.UNCERTAIN

    def test_aggregate_both_live_returns_live(self):
        """Both signals agree LIVE → result is LIVE."""
        aggregator = PassivePadAggregator()

        signals = [
            _make_live_signal(SignalName.PASSIVE_PAD),
            _make_live_signal(SignalName.TEXTURE),
        ]

        decision, score, confidence, attack, reason = aggregator._aggregate_signals(signals)
        assert decision == PadDecision.BONA_FIDE
        assert score >= 0.70

    def test_aggregate_both_spoof_returns_spoof(self):
        """Both signals agree SPOOF → result is SPOOF."""
        aggregator = PassivePadAggregator()

        signals = [
            _make_spoof_signal(SignalName.PASSIVE_PAD),
            _make_spoof_signal(SignalName.TEXTURE),
        ]

        decision, score, confidence, attack, reason = aggregator._aggregate_signals(signals)
        assert decision == PadDecision.PRESENTATION_ATTACK

    def test_high_confidence_spoof_overrides(self):
        """High-confidence spoof in ANY signal forces SPOOF (fail-closed)."""
        aggregator = PassivePadAggregator()

        signals = [
            _make_spoof_signal(SignalName.PASSIVE_PAD, confidence=0.90),
            _make_live_signal(SignalName.TEXTURE),  # Even if texture says live
        ]

        decision, score, confidence, attack, reason = aggregator._aggregate_signals(signals)
        assert decision == PadDecision.PRESENTATION_ATTACK
        assert "high-confidence" in reason.lower()

    def test_signal_disagreement_returns_uncertain(self):
        """Significant disagreement between signals → UNCERTAIN (fail-closed)."""
        aggregator = PassivePadAggregator()

        # PAD says live (0.90), texture says spoof (0.20) — large gap
        pad_signal = LivenessSignal(
            signal_name=SignalName.PASSIVE_PAD,
            score=0.90,
            confidence=0.70,  # Below the high-confidence override threshold
            is_live=True,
            attack_type=AttackType.NONE,
        )
        texture_signal = LivenessSignal(
            signal_name=SignalName.TEXTURE,
            score=0.20,
            confidence=0.60,
            is_live=False,
            attack_type=AttackType.PRINT,
        )

        decision, score, confidence, attack, reason = aggregator._aggregate_signals(
            [pad_signal, texture_signal]
        )
        assert decision == PadDecision.UNCERTAIN
        assert "disagreement" in reason.lower()

    def test_single_pad_signal_with_penalty(self):
        """Single PAD signal gets reduced confidence."""
        aggregator = PassivePadAggregator()

        signals = [_make_live_signal(SignalName.PASSIVE_PAD)]
        decision, score, confidence, attack, reason = aggregator._aggregate_signals(signals)
        # Confidence should be penalized for single signal
        assert confidence < 0.80 * 1.0  # 0.8 penalty

    def test_single_texture_signal_with_penalty(self):
        """Single texture signal gets even more reduced confidence."""
        aggregator = PassivePadAggregator()

        signals = [_make_live_signal(SignalName.TEXTURE)]
        decision, score, confidence, attack, reason = aggregator._aggregate_signals(signals)
        # Texture-only confidence should be heavily penalized
        assert confidence < 0.80 * 0.7

    def test_result_has_track_id(self):
        """Result preserves the track_id from the input face."""
        config = LivenessConfig(
            passive=PassiveLivenessConfig(enabled=False),
            texture=TextureLivenessConfig(enabled=False),
        )
        aggregator = PassivePadAggregator(config=config)
        aggregator.initialize()

        face = _make_face()
        result = aggregator.evaluate(face, _make_frame(), _make_quality())
        assert result.track_id == face.track_id

    def test_result_has_timestamp(self):
        """Result always has a timestamp."""
        config = LivenessConfig(
            passive=PassiveLivenessConfig(enabled=False),
            texture=TextureLivenessConfig(enabled=False),
        )
        aggregator = PassivePadAggregator(config=config)
        aggregator.initialize()

        result = aggregator.evaluate(_make_face(), _make_frame(), _make_quality())
        assert result.timestamp is not None

    def test_shutdown_is_safe(self):
        """Shutdown completes without error even if not initialized."""
        aggregator = PassivePadAggregator()
        aggregator.shutdown()  # Should not raise

    def test_attack_type_propagated_from_signals(self):
        """Attack type from signals is propagated to the result."""
        aggregator = PassivePadAggregator()

        signals = [
            _make_spoof_signal(SignalName.PASSIVE_PAD, confidence=0.5, attack=AttackType.REPLAY),
            _make_spoof_signal(SignalName.TEXTURE, confidence=0.5, attack=AttackType.REPLAY),
        ]

        decision, score, confidence, attack, reason = aggregator._aggregate_signals(signals)
        assert attack == AttackType.REPLAY
