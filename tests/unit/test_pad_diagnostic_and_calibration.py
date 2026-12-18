"""Comprehensive unit tests for PAD diagnostic, calibration, and reliability improvements.

Validates:
1. Model loading & ONNX inference session creation.
2. Unnormalized [0.0, 255.0] float32 tensor preprocessing.
3. Raw logits capture, softmax transformation, and class index mapping (0=print, 1=live, 2=replay).
4. Three-way decision boundaries (BONA_FIDE, PRESENTATION_ATTACK, UNCERTAIN, INSUFFICIENT_QUALITY).
5. Multi-track isolation & fail-closed security guarantees.
6. Cache TTL expiration preventing perpetual LIVE status.
7. Visualizer diagnostic card rendering & PiP debug crop.
"""

from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import MagicMock

import cv2
import numpy as np
import pytest

from app.config.schema import LivenessConfig, PassiveLivenessConfig, TextureLivenessConfig, VisualizationConfig
from app.core.contracts import BoundingBox, FaceDetection, FaceQuality, Frame, LivenessResult, LivenessSignal
from app.core.types import (
    AttackType,
    DetectionSecurityState,
    FaceQualityLevel,
    LivenessState,
    PadDecision,
    SignalName,
    TrackId,
)
from app.liveness.aggregator import PassivePadAggregator
from app.liveness.crop import extract_scaled_face_crop, get_scaled_crop_bbox
from app.liveness.minifasnet_provider import MiniFASNetPadProvider, _softmax
from app.liveness.visualization import LivenessVisualizer, PadVisualStatus


def _make_frame(h: int = 480, w: int = 640) -> Frame:
    return Frame(
        image=np.random.randint(50, 200, (h, w, 3), dtype=np.uint8),
        timestamp=datetime.now(timezone.utc),
        sequence_number=1,
        source_id="test_cam",
    )


def _make_face(track_id: int = 1, x1: float = 200, y1: float = 100, x2: float = 300, y2: float = 220) -> FaceDetection:
    return FaceDetection(
        bbox=BoundingBox(x1=x1, y1=y1, x2=x2, y2=y2),
        confidence=0.95,
        track_id=TrackId(track_id),
    )


def _make_quality(usable: bool = True, score: float = 0.85) -> FaceQuality:
    return FaceQuality(
        score=score if usable else 0.15,
        level=FaceQualityLevel.GOOD if usable else FaceQualityLevel.UNUSABLE,
        is_usable=usable,
        sharpness=0.85 if usable else 0.15,
        brightness=0.60 if usable else 0.10,
        yaw=5.0 if usable else 50.0,
        pitch=2.0 if usable else 45.0,
    )


class TestMiniFASNetCalibration:
    """Tests for MiniFASNet V2 preprocessing and raw output mapping."""

    def test_model_loads_from_installed_path(self):
        """Pretrained ONNX model loads successfully if present."""
        provider = MiniFASNetPadProvider()
        provider.initialize()
        model_file = Path("models/anti_spoof/minifasnet_v2.onnx")
        if model_file.exists():
            assert provider._model_available is True
            assert provider._session is not None
            provider.shutdown()

    def test_unnormalized_preprocessing(self):
        """Preprocessing retains [0.0, 255.0] unnormalized dynamic range."""
        provider = MiniFASNetPadProvider()
        crop = np.full((80, 80, 3), 200, dtype=np.uint8)
        tensor = provider._preprocess(crop)
        assert tensor.shape == (1, 3, 80, 80)
        assert tensor.dtype == np.float32
        assert abs(tensor.max() - 200.0) < 1e-4

    def test_raw_logits_captured_in_metadata(self):
        """Classification signal preserves raw logits in metadata."""
        provider = MiniFASNetPadProvider()
        logits = [-2.5, 3.8, -1.3]
        probs = _softmax(np.array(logits))
        signal = provider._classify(
            live_score=float(probs[1]),
            spoof_print_score=float(probs[0]),
            spoof_replay_score=float(probs[2]),
            raw_logits=logits,
        )
        assert signal.metadata["raw_logits"] == logits
        assert signal.is_live is True
        assert signal.score > 0.95
        assert signal.metadata["model_name"] == "MiniFASNetV2"


class TestAggregatorCalibration:
    """Tests for multi-signal fusion calibration."""

    def test_high_confidence_deep_learning_live_preserved(self):
        """MiniFASNet live score >= 0.85 dominates without veto from secondary texture."""
        config = LivenessConfig(
            passive=PassiveLivenessConfig(enabled=True, threshold=0.70, spoof_threshold=0.35),
            texture=TextureLivenessConfig(enabled=True),
        )
        aggregator = PassivePadAggregator(config=config)

        # Mock providers
        mock_pad_signal = LivenessSignal(
            signal_name=SignalName.PASSIVE_PAD,
            score=0.98,
            confidence=0.96,
            is_live=True,
            attack_type=AttackType.NONE,
            metadata={"raw_logits": [-3.0, 4.0, -1.5]},
        )
        mock_texture_signal = LivenessSignal(
            signal_name=SignalName.TEXTURE,
            score=0.60,
            confidence=0.20,
            is_live=True,
            attack_type=AttackType.NONE,
        )

        aggregator._pad_provider.evaluate = MagicMock(return_value=mock_pad_signal)
        aggregator._texture_provider.evaluate = MagicMock(return_value=mock_texture_signal)

        result = aggregator.evaluate(_make_face(), _make_frame(), _make_quality())
        assert result.decision == PadDecision.BONA_FIDE
        assert result.score >= 0.90
        assert not result.attack_suspected

    def test_spoof_detection_not_derailed_by_texture_noise(self):
        """MiniFASNet spoof detection is not converted to UNCERTAIN by texture score."""
        config = LivenessConfig(
            passive=PassiveLivenessConfig(enabled=True, threshold=0.70, spoof_threshold=0.35),
            texture=TextureLivenessConfig(enabled=True),
        )
        aggregator = PassivePadAggregator(config=config)

        mock_pad_signal = LivenessSignal(
            signal_name=SignalName.PASSIVE_PAD,
            score=0.01,
            confidence=0.98,
            is_live=False,
            attack_type=AttackType.REPLAY,
            metadata={"raw_logits": [-1.0, -2.5, 3.5]},
        )
        mock_texture_signal = LivenessSignal(
            signal_name=SignalName.TEXTURE,
            score=0.75,
            confidence=0.50,
            is_live=True,
            attack_type=AttackType.NONE,
        )

        aggregator._pad_provider.evaluate = MagicMock(return_value=mock_pad_signal)
        aggregator._texture_provider.evaluate = MagicMock(return_value=mock_texture_signal)

        result = aggregator.evaluate(_make_face(), _make_frame(), _make_quality())
        assert result.decision == PadDecision.PRESENTATION_ATTACK
        assert result.attack_suspected is True
        assert result.attack_type == AttackType.REPLAY

    def test_unusable_quality_strictly_gated(self):
        """Unusable quality yields INSUFFICIENT_QUALITY and never LIVE or SPOOF."""
        aggregator = PassivePadAggregator()
        result = aggregator.evaluate(_make_face(), _make_frame(), _make_quality(usable=False))
        assert result.decision == PadDecision.INSUFFICIENT_QUALITY
        assert result.score == 0.0
        assert result.attack_suspected is False


class TestTrackIsolationAndTTL:
    """Tests for per-track multi-person isolation and cache expiration."""

    def test_multi_track_isolation(self):
        """Track 1 (live) and Track 2 (spoof) maintain independent decisions."""
        viz = LivenessVisualizer(ttl_seconds=3.0)
        img = np.zeros((480, 640, 3), dtype=np.uint8)

        face1 = _make_face(track_id=1, x1=50, y1=50, x2=150, y2=150)
        face2 = _make_face(track_id=2, x1=300, y1=50, x2=400, y2=150)

        res1 = LivenessResult(
            state=LivenessState.LIVE,
            decision=PadDecision.BONA_FIDE,
            score=0.99,
            confidence=0.98,
            signals=[],
            attack_type=AttackType.NONE,
            attack_suspected=False,
            reason="Live verified",
            model_name="MiniFASNetV2",
            model_version="2.0.0",
            track_id=TrackId(1),
            timestamp=datetime.now(timezone.utc),
        )

        res2 = LivenessResult(
            state=LivenessState.SPOOF,
            decision=PadDecision.PRESENTATION_ATTACK,
            score=0.02,
            confidence=0.96,
            signals=[],
            attack_type=AttackType.PRINT,
            attack_suspected=True,
            reason="Print attack",
            model_name="MiniFASNetV2",
            model_version="2.0.0",
            track_id=TrackId(2),
            timestamp=datetime.now(timezone.utc),
        )

        # Render frame with both tracks
        annotated = viz.render(
            img.copy(),
            faces=[face1, face2],
            liveness_results=[res1, res2],
            qualities=[_make_quality(), _make_quality()],
        )
        assert annotated is not None

        # Check resolved security statuses
        stat1 = viz.resolve_security_status(TrackId(1), face1, _make_quality(), fresh_result=res1)
        stat2 = viz.resolve_security_status(TrackId(2), face2, _make_quality(), fresh_result=res2)

        assert stat1.security_state == DetectionSecurityState.LIVE
        assert stat1.live_score == 0.99
        assert stat2.security_state == DetectionSecurityState.NOT_LIVE
        assert stat2.spoof_score == 0.98

    def test_cache_ttl_expiration_to_pending(self):
        """Stale cached decision reverts to PAD_PENDING after TTL expires."""
        viz = LivenessVisualizer(ttl_seconds=1.0)
        face = _make_face(track_id=1)
        res = LivenessResult(
            state=LivenessState.LIVE,
            decision=PadDecision.BONA_FIDE,
            score=0.95,
            confidence=0.90,
            signals=[],
            attack_type=AttackType.NONE,
            attack_suspected=False,
            reason="Live verified",
            model_name="MiniFASNetV2",
            model_version="2.0.0",
            track_id=TrackId(1),
            timestamp=datetime.now(timezone.utc),
        )

        # Cache result at t=0
        viz.render(np.zeros((480, 640, 3), dtype=np.uint8), faces=[face], liveness_results=[res], now=0.0)

        # Fresh query at t=0.5 -> still LIVE
        stat_fresh = viz.resolve_security_status(TrackId(1), face, _make_quality(), now=0.5)
        assert stat_fresh.security_state == DetectionSecurityState.LIVE

        # Query at t=2.0 (> TTL 1.0s) -> expires to PAD_PENDING
        stat_expired = viz.resolve_security_status(TrackId(1), face, _make_quality(), now=2.5)
        assert stat_expired.security_state == DetectionSecurityState.PAD_PENDING
        assert "expired" in stat_expired.reason.lower()


class TestDiagnosticPipAndDisplay:
    """Tests for diagnostic card formatting and picture-in-picture debug mode."""

    def test_pip_debug_rendering(self):
        """Picture-in-picture debug crop renders when show_pad_debug_crop is True."""
        viz = LivenessVisualizer(show_pad_debug_crop=True)
        img = np.zeros((480, 640, 3), dtype=np.uint8)
        face = _make_face(track_id=1)
        annotated = viz.render(img, faces=[face])
        assert annotated is not None
        # Verify non-empty pixels in PiP corner (bottom-right)
        pip_region = annotated[480 - 100 : 480 - 10, 640 - 100 : 640 - 10]
        assert np.any(pip_region > 0)

    def test_diagnostic_card_includes_model_and_logits(self):
        """Status cards show Model name and Raw logits when available."""
        viz = LivenessVisualizer(mode="detailed")
        img = np.zeros((480, 640, 3), dtype=np.uint8)
        face = _make_face(track_id=1)

        sig = LivenessSignal(
            signal_name=SignalName.PASSIVE_PAD,
            score=0.96,
            confidence=0.92,
            is_live=True,
            attack_type=AttackType.NONE,
            metadata={
                "model_name": "MiniFASNetV2",
                "model_version": "2.0.0",
                "raw_logits": [-2.5, 3.8, -1.3],
            },
        )
        res = LivenessResult(
            state=LivenessState.LIVE,
            decision=PadDecision.BONA_FIDE,
            score=0.96,
            confidence=0.92,
            signals=[sig],
            attack_type=AttackType.NONE,
            attack_suspected=False,
            reason="Live verified",
            model_name="MiniFASNetV2",
            model_version="2.0.0",
            track_id=TrackId(1),
            timestamp=datetime.now(timezone.utc),
        )

        status = viz._resolve_status(TrackId(1), res, _make_quality(), 0.0, has_face=True)
        assert status.model_info == "MiniFASNetV2 v2.0.0"
        assert status.raw_logits == [-2.5, 3.8, -1.3]
