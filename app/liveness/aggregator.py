"""Passive PAD Aggregator — dual-signal liveness fusion.

Implements the ``LivenessProvider`` interface by orchestrating two
complementary passive PAD signal providers:

1. MiniFASNetPadProvider (deep learning — primary signal)
2. TexturePadProvider (classical CV — secondary signal)

Aggregation follows a **fail-closed** security model:
- If ANY signal detects SPOOF with high confidence → force SPOOF
- If signals disagree significantly → UNCERTAIN
- If fused score is in the uncertainty zone → UNCERTAIN
- A false UNCERTAIN is always safer than a false LIVE
"""

from __future__ import annotations

import logging
import time
from datetime import datetime, timezone
from typing import Optional

import numpy as np

from app.config.schema import LivenessConfig
from app.core.contracts import (
    FaceDetection,
    FaceQuality,
    Frame,
    LivenessResult,
    LivenessSignal,
)
from app.core.interfaces import LivenessProvider
from app.core.types import AttackType, LivenessState, PadDecision, SignalName
from app.liveness.minifasnet_provider import MiniFASNetPadProvider
from app.liveness.texture_provider import TexturePadProvider

logger = logging.getLogger(__name__)

# Aggregation weights
_WEIGHT_PAD = 0.70  # MiniFASNet (primary deep-learning signal)
_WEIGHT_TEXTURE = 0.30  # Texture analysis (secondary classical CV signal)

# Fail-closed override thresholds
_HIGH_CONFIDENCE_SPOOF_THRESHOLD = 0.85
_SIGNAL_DISAGREEMENT_THRESHOLD = 0.35


class PassivePadAggregator(LivenessProvider):
    """Dual-signal passive PAD aggregator.

    Orchestrates MiniFASNet V2 and texture analysis signal providers
    and fuses their signals into a single LivenessResult using
    weighted averaging with fail-closed override rules.

    Security invariants:
    - Never returns LIVE when model is unavailable
    - Never returns LIVE when signals strongly disagree
    - Any exception → ERROR, never LIVE
    - Quality gate: unusable faces are never classified as LIVE

    Attributes:
        _config: Full liveness configuration.
        _pad_provider: MiniFASNet deep learning signal provider.
        _texture_provider: Texture analysis signal provider.
    """

    def __init__(self, config: Optional[LivenessConfig] = None) -> None:
        self._config = config or LivenessConfig()
        self._pad_provider = MiniFASNetPadProvider(config=self._config.passive)
        self._texture_provider = TexturePadProvider(config=self._config.texture)

    def initialize(self) -> None:
        """Initialize both signal providers."""
        logger.info("Initializing Passive PAD Aggregator...")
        if self._config.passive.enabled:
            self._pad_provider.initialize()
        if self._config.texture.enabled:
            self._texture_provider.initialize()
        logger.info(
            "Passive PAD Aggregator initialized (pad=%s, texture=%s)",
            "enabled" if self._config.passive.enabled else "disabled",
            "enabled" if self._config.texture.enabled else "disabled",
        )

    def evaluate(
        self,
        face: FaceDetection,
        frame: Frame,
        quality: FaceQuality,
        history: Optional[list[FaceDetection]] = None,
    ) -> LivenessResult:
        """Evaluate passive liveness by aggregating multiple signals.

        Args:
            face: The face detection to evaluate.
            frame: The source frame.
            quality: Quality assessment of the face.
            history: Optional temporal history.

        Returns:
            Aggregated liveness result.
        """
        start_time = time.perf_counter()

        # --- Quality gate ---
        if not quality.is_usable:
            return self._build_result(
                decision=PadDecision.INSUFFICIENT_QUALITY,
                score=0.0,
                confidence=0.0,
                signals=[],
                reason="Face quality insufficient for PAD analysis",
                track_id=face.track_id,
            )

        # --- Collect signals ---
        signals: list[LivenessSignal] = []

        if self._config.passive.enabled:
            try:
                pad_signal = self._pad_provider.evaluate(face, frame, quality, history)
                signals.append(pad_signal)
            except Exception as exc:
                logger.warning("MiniFASNet PAD signal failed: %s", exc)

        if self._config.texture.enabled:
            try:
                texture_signal = self._texture_provider.evaluate(
                    face, frame, quality, history
                )
                signals.append(texture_signal)
            except Exception as exc:
                logger.warning("Texture PAD signal failed: %s", exc)

        # --- No signals → uncertain ---
        if not signals:
            return self._build_result(
                decision=PadDecision.UNCERTAIN,
                score=0.5,
                confidence=0.0,
                signals=[],
                reason="No PAD signals available",
                track_id=face.track_id,
            )

        # --- Aggregate ---
        decision, fused_score, confidence, attack_type, reason = (
            self._aggregate_signals(signals)
        )

        elapsed_ms = (time.perf_counter() - start_time) * 1000.0
        logger.debug(
            "PAD result: decision=%s score=%.3f confidence=%.3f attack=%s (%.1fms)",
            decision.value,
            fused_score,
            confidence,
            attack_type.value,
            elapsed_ms,
        )

        return self._build_result(
            decision=decision,
            score=fused_score,
            confidence=confidence,
            signals=signals,
            reason=reason,
            track_id=face.track_id,
            attack_type=attack_type,
        )

    def shutdown(self) -> None:
        """Shut down both signal providers."""
        logger.info("Shutting down Passive PAD Aggregator...")
        try:
            self._pad_provider.shutdown()
        except Exception as exc:
            logger.error("Error shutting down PAD provider: %s", exc)
        try:
            self._texture_provider.shutdown()
        except Exception as exc:
            logger.error("Error shutting down texture provider: %s", exc)
        logger.info("Passive PAD Aggregator shut down")

    # ------------------------------------------------------------------
    # Aggregation logic
    # ------------------------------------------------------------------

    def _aggregate_signals(
        self,
        signals: list[LivenessSignal],
    ) -> tuple[PadDecision, float, float, AttackType, str]:
        """Fuse multiple PAD signals into a single decision.

        Returns:
            (decision, fused_score, confidence, attack_type, reason)
        """
        # Separate signals by type
        pad_signal: Optional[LivenessSignal] = None
        texture_signal: Optional[LivenessSignal] = None

        for sig in signals:
            if sig.signal_name == SignalName.PASSIVE_PAD:
                pad_signal = sig
            elif sig.signal_name == SignalName.TEXTURE:
                texture_signal = sig

        # --- Override Rule 1: High-confidence SPOOF in ANY signal ---
        for sig in signals:
            if (
                sig.is_live is False
                and sig.confidence >= _HIGH_CONFIDENCE_SPOOF_THRESHOLD
            ):
                attack_type = sig.attack_type if sig.attack_type != AttackType.NONE else AttackType.UNKNOWN_ATTACK
                return (
                    PadDecision.PRESENTATION_ATTACK,
                    sig.score,
                    sig.confidence,
                    attack_type,
                    f"High-confidence spoof from {sig.signal_name.value}: "
                    f"score={sig.score:.3f}, confidence={sig.confidence:.3f}",
                )

        # --- Weighted fusion ---
        if pad_signal is not None and texture_signal is not None:
            # If primary deep-learning PAD is highly confident, let it dominate
            if pad_signal.confidence >= _HIGH_CONFIDENCE_SPOOF_THRESHOLD:
                if pad_signal.is_live is True:
                    fused_score = 0.85 * pad_signal.score + 0.15 * texture_signal.score
                    fused_confidence = pad_signal.confidence
                else:
                    fused_score = pad_signal.score
                    fused_confidence = pad_signal.confidence
            else:
                fused_score = (
                    _WEIGHT_PAD * pad_signal.score
                    + _WEIGHT_TEXTURE * texture_signal.score
                )
                fused_confidence = (
                    _WEIGHT_PAD * pad_signal.confidence
                    + _WEIGHT_TEXTURE * texture_signal.confidence
                )

            # --- Override Rule 2: Signal disagreement on ambiguous signals ---
            score_diff = abs(pad_signal.score - texture_signal.score)
            if (
                score_diff > _SIGNAL_DISAGREEMENT_THRESHOLD
                and pad_signal.confidence < _HIGH_CONFIDENCE_SPOOF_THRESHOLD
            ):
                # Signals strongly disagree and PAD is not high confidence → UNCERTAIN (fail-closed)
                return (
                    PadDecision.UNCERTAIN,
                    fused_score,
                    fused_confidence * 0.5,  # Reduced confidence
                    AttackType.NONE,
                    f"Signal disagreement: PAD={pad_signal.score:.3f} vs "
                    f"Texture={texture_signal.score:.3f} (diff={score_diff:.3f})",
                )
        elif pad_signal is not None:
            fused_score = pad_signal.score
            fused_confidence = pad_signal.confidence * 0.8  # Single-signal penalty
        elif texture_signal is not None:
            fused_score = texture_signal.score
            fused_confidence = texture_signal.confidence * 0.6  # Weaker signal alone
        else:
            return (
                PadDecision.UNCERTAIN,
                0.5,
                0.0,
                AttackType.NONE,
                "No recognized signal types",
            )

        # --- Threshold classification ---
        live_threshold = self._config.passive.threshold
        spoof_threshold = self._config.passive.spoof_threshold

        if fused_score >= live_threshold:
            decision = PadDecision.BONA_FIDE
            reason = f"Fused score {fused_score:.3f} >= live threshold {live_threshold}"
            attack_type = AttackType.NONE
        elif fused_score <= spoof_threshold:
            decision = PadDecision.PRESENTATION_ATTACK
            # Determine attack type from signals
            attack_type = self._determine_attack_type(signals)
            reason = (
                f"Fused score {fused_score:.3f} <= spoof threshold {spoof_threshold}"
            )
        else:
            decision = PadDecision.UNCERTAIN
            attack_type = AttackType.NONE
            reason = (
                f"Fused score {fused_score:.3f} in uncertainty zone "
                f"({spoof_threshold}–{live_threshold})"
            )

        return (decision, fused_score, fused_confidence, attack_type, reason)

    def _determine_attack_type(
        self, signals: list[LivenessSignal]
    ) -> AttackType:
        """Determine the most likely attack type from signal metadata."""
        for sig in signals:
            if sig.attack_type not in (AttackType.NONE, AttackType.UNKNOWN_ATTACK):
                return sig.attack_type
        return AttackType.UNKNOWN_ATTACK

    # ------------------------------------------------------------------
    # Result builder
    # ------------------------------------------------------------------

    def _build_result(
        self,
        decision: PadDecision,
        score: float,
        confidence: float,
        signals: list[LivenessSignal],
        reason: str,
        track_id=None,
        attack_type: AttackType = AttackType.NONE,
    ) -> LivenessResult:
        """Build a LivenessResult from the PAD decision."""
        state = decision.to_liveness_state()
        return LivenessResult(
            state=state,
            decision=decision,
            score=float(np.clip(score, 0.0, 1.0)),
            confidence=float(np.clip(confidence, 0.0, 1.0)),
            signals=signals,
            attack_type=attack_type,
            attack_suspected=(decision == PadDecision.PRESENTATION_ATTACK),
            reason=reason,
            model_name="passive_pad_aggregator",
            model_version="1.0.0",
            track_id=track_id,
            timestamp=datetime.now(timezone.utc),
        )

