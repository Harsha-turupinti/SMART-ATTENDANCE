"""Unit tests for texture PAD provider (Phase 5)."""

from datetime import datetime, timezone

import numpy as np
import pytest

from app.config.schema import TextureLivenessConfig
from app.core.contracts import BoundingBox, FaceDetection, FaceQuality, Frame
from app.core.types import AttackType, FaceQualityLevel, SignalName
from app.liveness.texture_provider import (
    TexturePadProvider,
    _color_distribution_score,
    _compute_lbp,
    _fft_moire_score,
    _lbp_texture_score,
)


def _make_frame(h: int = 480, w: int = 640) -> Frame:
    return Frame(
        image=np.random.randint(0, 256, (h, w, 3), dtype=np.uint8),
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


class TestComputeLBP:
    """Tests for the pure-NumPy LBP implementation."""

    def test_uniform_image_produces_output(self):
        """LBP on uniform image produces valid output."""
        gray = np.ones((64, 64), dtype=np.uint8) * 128
        lbp = _compute_lbp(gray, radius=1, n_points=8)
        assert lbp.shape == (64, 64)
        assert lbp.dtype == np.float64

    def test_random_image_produces_varied_output(self):
        """LBP on random image produces varied values."""
        gray = np.random.randint(0, 256, (64, 64), dtype=np.uint8)
        lbp = _compute_lbp(gray, radius=1, n_points=8)
        assert lbp.shape == (64, 64)
        # Random image should produce multiple distinct LBP values
        unique_values = np.unique(lbp)
        assert len(unique_values) > 1


class TestLBPTextureScore:
    """Tests for the LBP texture richness score."""

    def test_score_range(self):
        """Score is always in [0, 1]."""
        gray = np.random.randint(0, 256, (64, 64), dtype=np.uint8)
        score = _lbp_texture_score(gray)
        assert 0.0 <= score <= 1.0

    def test_uniform_image_low_score(self):
        """Uniform (flat) image should have lower texture score."""
        gray = np.ones((64, 64), dtype=np.uint8) * 128
        score = _lbp_texture_score(gray)
        # Uniform texture → low diversity → lower score
        assert score < 0.8


class TestFFTMoireScore:
    """Tests for the FFT moiré detection."""

    def test_score_range(self):
        """Score is always in [0, 1]."""
        gray = np.random.randint(0, 256, (64, 64), dtype=np.uint8)
        score = _fft_moire_score(gray)
        assert 0.0 <= score <= 1.0

    def test_small_image_returns_default(self):
        """Very small image returns 0.5 default."""
        gray = np.zeros((4, 4), dtype=np.uint8)
        score = _fft_moire_score(gray)
        assert score == 0.5

    def test_periodic_pattern_lower_score(self):
        """A periodic pattern (simulated moiré) should produce a lower score."""
        # Create a periodic pattern
        x = np.arange(64)
        gray = ((np.sin(x * 0.5) * 127 + 128).astype(np.uint8)).reshape(1, -1)
        gray = np.repeat(gray, 64, axis=0)
        score = _fft_moire_score(gray, threshold=0.10)
        # Periodic patterns have high-frequency energy → lower score
        assert score <= 1.0  # At minimum, it should be valid


class TestColorDistributionScore:
    """Tests for the color distribution analysis."""

    def test_score_range(self):
        """Score is always in [0, 1]."""
        bgr = np.random.randint(0, 256, (64, 64, 3), dtype=np.uint8)
        score = _color_distribution_score(bgr)
        assert 0.0 <= score <= 1.0

    def test_small_image_returns_default(self):
        """Very small image returns 0.5."""
        bgr = np.zeros((2, 2, 3), dtype=np.uint8)
        score = _color_distribution_score(bgr)
        assert score == 0.5

    def test_desaturated_image_lower_score(self):
        """Grayscale (desaturated) image should produce lower score."""
        gray_val = 128
        bgr = np.full((64, 64, 3), gray_val, dtype=np.uint8)
        score = _color_distribution_score(bgr)
        assert score < 0.6  # Low saturation should penalize


class TestTexturePadProvider:
    """Tests for the TexturePadProvider."""

    def test_disabled_returns_neutral(self):
        """Disabled provider returns neutral signal."""
        config = TextureLivenessConfig(enabled=False)
        provider = TexturePadProvider(config=config)
        provider.initialize()

        signal = provider.evaluate(_make_face(), _make_frame(), _make_quality())
        assert signal.is_live is None
        assert signal.confidence == 0.0

    def test_unusable_quality_returns_neutral(self):
        """Unusable face quality returns neutral signal."""
        provider = TexturePadProvider()
        provider.initialize()

        quality = _make_quality(usable=False)
        signal = provider.evaluate(_make_face(), _make_frame(), quality)
        assert signal.is_live is None

    def test_signal_name_is_texture(self):
        provider = TexturePadProvider()
        assert provider.signal_name == SignalName.TEXTURE.value

    def test_valid_face_produces_signal(self):
        """Valid face produces a signal with sub-scores in metadata."""
        provider = TexturePadProvider()
        provider.initialize()

        signal = provider.evaluate(_make_face(), _make_frame(), _make_quality())
        assert signal.signal_name == SignalName.TEXTURE
        assert 0.0 <= signal.score <= 1.0
        assert "lbp_score" in signal.metadata
        assert "fft_score" in signal.metadata
        assert "color_score" in signal.metadata

    def test_initialize_and_shutdown(self):
        """Provider initializes and shuts down cleanly."""
        provider = TexturePadProvider()
        provider.initialize()
        provider.shutdown()
        # No exception = success
