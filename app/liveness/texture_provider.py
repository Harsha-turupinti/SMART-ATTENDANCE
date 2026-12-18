"""Texture-based Passive PAD signal provider.

Uses classical computer vision techniques — Local Binary Patterns (LBP),
FFT frequency analysis, and color distribution analysis — to detect
presentation attacks.

This provider catches screen replay artifacts (moiré patterns, unnatural
color distributions) and print attack textures that may escape
deep-learning-only detection.

No deep learning model is required. Pure OpenCV + NumPy implementation.
"""

from __future__ import annotations

import logging
from typing import Optional

import cv2
import numpy as np

from app.config.schema import TextureLivenessConfig
from app.core.contracts import (
    FaceDetection,
    FaceQuality,
    Frame,
    LivenessSignal,
)
from app.core.interfaces import LivenessSignalProvider
from app.core.types import AttackType, SignalName
from app.liveness.crop import extract_face_region

logger = logging.getLogger(__name__)


def _compute_lbp(
    gray: np.ndarray,
    radius: int = 1,
    n_points: int = 8,
) -> np.ndarray:
    """Compute Local Binary Pattern for a grayscale image.

    Implements uniform circular LBP using pure NumPy (no scikit-image dependency).

    Args:
        gray: Grayscale image (H, W), uint8.
        radius: LBP circular neighborhood radius.
        n_points: Number of neighbor sample points.

    Returns:
        LBP image of the same shape as input (float64).
    """
    h, w = gray.shape
    lbp = np.zeros((h, w), dtype=np.float64)

    for i in range(n_points):
        angle = 2.0 * np.pi * i / n_points
        dx = radius * np.cos(angle)
        dy = -radius * np.sin(angle)

        # Bilinear interpolation coordinates
        fx = int(np.floor(dx))
        fy = int(np.floor(dy))
        cx = fx + 1
        cy = fy + 1
        tx = dx - fx
        ty = dy - fy

        # Boundary-safe region
        y_start = max(0, -min(fy, cy))
        y_end = min(h, h - max(fy, cy))
        x_start = max(0, -min(fx, cx))
        x_end = min(w, w - max(fx, cx))

        if y_start >= y_end or x_start >= x_end:
            continue

        # Bilinear interpolated neighbor value
        center = gray[y_start:y_end, x_start:x_end].astype(np.float64)
        neighbor = (
            (1 - tx) * (1 - ty) * gray[y_start + fy : y_end + fy, x_start + fx : x_end + fx]
            + tx * (1 - ty) * gray[y_start + fy : y_end + fy, x_start + cx : x_end + cx]
            + (1 - tx) * ty * gray[y_start + cy : y_end + cy, x_start + fx : x_end + fx]
            + tx * ty * gray[y_start + cy : y_end + cy, x_start + cx : x_end + cx]
        ).astype(np.float64)

        # LBP bit: 1 if neighbor >= center
        lbp[y_start:y_end, x_start:x_end] += (neighbor >= center).astype(np.float64) * (
            2**i
        )

    return lbp


def _lbp_texture_score(
    gray: np.ndarray,
    radius: int = 1,
    n_points: int = 8,
) -> float:
    """Compute a texture richness score from LBP histogram.

    Live faces exhibit richer micro-texture diversity than print/screen
    reproductions. We measure this as histogram entropy and uniformity.

    Returns:
        Score in [0, 1] where higher = more likely live.
    """
    lbp = _compute_lbp(gray, radius, n_points)

    # Build normalized histogram
    n_bins = n_points + 2  # uniform LBP has n_points + 2 bins
    hist, _ = np.histogram(lbp.ravel(), bins=n_bins, range=(0, n_bins))
    hist = hist.astype(np.float64)
    total = hist.sum()
    if total == 0:
        return 0.5

    hist_norm = hist / total

    # Shannon entropy (higher = richer texture = more likely live)
    epsilon = 1e-10
    entropy = -np.sum(hist_norm * np.log2(hist_norm + epsilon))
    max_entropy = np.log2(n_bins)

    # Normalize entropy to [0, 1]
    entropy_score = float(entropy / max_entropy) if max_entropy > 0 else 0.5

    # Uniformity penalty: if one bin dominates, texture is flat (likely spoof)
    max_bin_ratio = float(hist_norm.max())
    uniformity_penalty = max(0.0, max_bin_ratio - 0.3)
    uniformity_score = max(0.0, 1.0 - uniformity_penalty * 2.0)

    # Combine
    return float(np.clip(0.6 * entropy_score + 0.4 * uniformity_score, 0.0, 1.0))


def _fft_moire_score(gray: np.ndarray, threshold: float = 0.15) -> float:
    """Detect moiré patterns via FFT frequency analysis.

    Screen replays produce characteristic periodic patterns (moiré)
    from the pixel grid interference. These show as high-frequency
    peaks in the 2D FFT power spectrum.

    Returns:
        Score in [0, 1] where higher = more likely live (less moiré).
    """
    if gray.shape[0] < 8 or gray.shape[1] < 8:
        return 0.5

    # Resize for consistent FFT analysis
    resized = cv2.resize(gray, (64, 64), interpolation=cv2.INTER_LINEAR)

    # 2D FFT
    f_transform = np.fft.fft2(resized.astype(np.float64))
    f_shift = np.fft.fftshift(f_transform)
    magnitude = np.abs(f_shift)

    # Avoid log(0)
    magnitude = np.log1p(magnitude)

    # Normalize
    total_energy = magnitude.sum()
    if total_energy < 1e-6:
        return 0.5

    # High-frequency ring energy (outer 25% of spectrum)
    h, w = magnitude.shape
    cy, cx = h // 2, w // 2
    inner_radius = min(cy, cx) * 0.75

    y_coords, x_coords = np.ogrid[:h, :w]
    dist_from_center = np.sqrt((y_coords - cy) ** 2 + (x_coords - cx) ** 2)
    outer_mask = dist_from_center > inner_radius

    high_freq_energy = magnitude[outer_mask].sum()
    high_freq_ratio = high_freq_energy / total_energy

    # High moiré energy → likely screen replay
    if high_freq_ratio > threshold:
        # Higher ratio → lower score (more likely spoof)
        score = max(0.0, 1.0 - (high_freq_ratio - threshold) / (1.0 - threshold))
    else:
        score = 1.0

    return float(np.clip(score, 0.0, 1.0))


def _color_distribution_score(bgr_crop: np.ndarray) -> float:
    """Analyze color distribution to detect print/screen attacks.

    Live faces have natural skin tone distributions. Print attacks
    show reduced color range; screen replays show shifted saturation.

    Returns:
        Score in [0, 1] where higher = more likely live.
    """
    if bgr_crop.shape[0] < 4 or bgr_crop.shape[1] < 4:
        return 0.5

    # Convert to HSV
    hsv = cv2.cvtColor(bgr_crop, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)

    # Saturation analysis: live faces have moderate saturation
    mean_sat = float(s.mean())
    sat_std = float(s.std())

    # Very low saturation → desaturated print
    # Very high saturation → oversaturated screen
    if mean_sat < 20:
        sat_score = 0.2
    elif mean_sat > 200:
        sat_score = 0.3
    else:
        # Moderate saturation is natural
        sat_score = min(1.0, sat_std / 40.0)  # Diversity matters

    # Hue diversity: live skin has specific hue range, spoofs may differ
    hue_std = float(h.std())
    hue_score = min(1.0, hue_std / 25.0)

    # Value (brightness) uniformity: screens have very uniform brightness
    v_std = float(v.std())
    if v_std < 10:
        # Very uniform = likely screen
        brightness_score = 0.3
    else:
        brightness_score = min(1.0, v_std / 40.0)

    return float(np.clip(
        0.4 * sat_score + 0.3 * hue_score + 0.3 * brightness_score,
        0.0,
        1.0,
    ))


class TexturePadProvider(LivenessSignalProvider):
    """Classical CV texture-based PAD signal provider.

    Combines three complementary texture/frequency/color analyses:
    1. LBP histogram entropy (micro-texture richness)
    2. FFT moiré detection (screen replay artifacts)
    3. Color distribution analysis (saturation/hue abnormality)

    No deep learning model is used — purely OpenCV + NumPy.

    Attributes:
        _config: Texture liveness configuration.
    """

    def __init__(self, config: Optional[TextureLivenessConfig] = None) -> None:
        self._config = config or TextureLivenessConfig()

    def initialize(self) -> None:
        """No-op: texture analysis requires no model loading."""
        logger.info(
            "Texture PAD provider initialized (LBP r=%d p=%d, FFT threshold=%.2f)",
            self._config.lbp_radius,
            self._config.lbp_points,
            self._config.fft_threshold,
        )

    def evaluate(
        self,
        face: FaceDetection,
        frame: Frame,
        quality: FaceQuality,
        history: Optional[list[FaceDetection]] = None,
    ) -> LivenessSignal:
        """Evaluate texture-based liveness for a single face.

        Args:
            face: Detected face with bounding box.
            frame: Source frame image.
            quality: Quality assessment.
            history: Optional temporal history (unused).

        Returns:
            LivenessSignal with texture analysis results.
        """
        if not self._config.enabled:
            return self._neutral_signal("Provider disabled")

        if not quality.is_usable:
            return self._neutral_signal("Face quality insufficient")

        # Extract face region
        crop = extract_face_region(frame.image, face.bbox, padding=0.15)
        if crop is None:
            return self._neutral_signal("Face crop extraction failed")

        try:
            # Convert to grayscale for LBP and FFT
            gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)

            # Sub-signal 1: LBP texture analysis
            lbp_score = _lbp_texture_score(
                gray,
                radius=self._config.lbp_radius,
                n_points=self._config.lbp_points,
            )

            # Sub-signal 2: FFT moiré detection
            fft_score = _fft_moire_score(gray, threshold=self._config.fft_threshold)

            # Sub-signal 3: Color distribution
            color_score = _color_distribution_score(crop)

            # Weighted fusion
            texture_score = (
                0.40 * lbp_score
                + 0.35 * fft_score
                + 0.25 * color_score
            )

            # Determine liveness
            confidence = min(1.0, abs(texture_score - 0.5) * 2.0)

            if texture_score >= self._config.min_score:
                is_live = True
                attack_type = AttackType.NONE
            elif texture_score < 0.30:
                is_live = False
                # Determine attack type from sub-signals
                if fft_score < 0.4:
                    attack_type = AttackType.REPLAY  # Moiré detected
                else:
                    attack_type = AttackType.PRINT  # Texture flat
            else:
                is_live = None  # Uncertain
                attack_type = AttackType.NONE

            return LivenessSignal(
                signal_name=SignalName.TEXTURE,
                score=float(np.clip(texture_score, 0.0, 1.0)),
                confidence=confidence,
                is_live=is_live,
                attack_type=attack_type,
                metadata={
                    "lbp_score": lbp_score,
                    "fft_score": fft_score,
                    "color_score": color_score,
                },
            )

        except Exception as exc:
            logger.warning("Texture PAD analysis failed: %s", exc)
            return self._neutral_signal(f"Analysis error: {exc}")

    def shutdown(self) -> None:
        """No-op: no resources to release."""
        logger.info("Texture PAD provider shut down")

    @property
    def signal_name(self) -> str:
        """Signal provider identifier."""
        return SignalName.TEXTURE.value

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _neutral_signal(self, reason: str) -> LivenessSignal:
        """Create a neutral (uncertain) signal."""
        return LivenessSignal(
            signal_name=SignalName.TEXTURE,
            score=0.5,
            confidence=0.0,
            is_live=None,
            attack_type=AttackType.NONE,
            metadata={"reason": reason},
        )
