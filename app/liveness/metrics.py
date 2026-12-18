"""Liveness / PAD metrics tracking.

Provides observability into PAD processing performance and decision
distribution for monitoring and threshold calibration.
"""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass, field
from typing import Optional

from app.core.types import PadDecision

logger = logging.getLogger(__name__)


@dataclass
class LivenessMetrics:
    """Snapshot of PAD performance metrics.

    Attributes:
        total_evaluations: Total PAD evaluations performed.
        live_count: Faces classified as BONA_FIDE.
        spoof_count: Faces classified as PRESENTATION_ATTACK.
        uncertain_count: Faces classified as UNCERTAIN.
        error_count: Faces that produced errors.
        quality_skip_count: Faces skipped due to insufficient quality.
        avg_latency_ms: Average PAD evaluation latency.
        max_latency_ms: Maximum PAD evaluation latency observed.
        pad_signal_available: Whether the MiniFASNet model is loaded.
    """

    total_evaluations: int = 0
    live_count: int = 0
    spoof_count: int = 0
    uncertain_count: int = 0
    error_count: int = 0
    quality_skip_count: int = 0
    avg_latency_ms: float = 0.0
    max_latency_ms: float = 0.0
    pad_signal_available: bool = False


class LivenessMetricsTracker:
    """Thread-safe PAD metrics collector.

    Tracks decision distribution, latency, and availability
    for the passive liveness subsystem.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._total = 0
        self._live = 0
        self._spoof = 0
        self._uncertain = 0
        self._error = 0
        self._quality_skip = 0
        self._latency_sum = 0.0
        self._max_latency = 0.0
        self._pad_available = False

    def record_evaluation(
        self,
        decision: PadDecision,
        latency_ms: float,
    ) -> None:
        """Record a single PAD evaluation result.

        Args:
            decision: The PAD classification outcome.
            latency_ms: Wall-clock time for the evaluation in milliseconds.
        """
        with self._lock:
            self._total += 1
            self._latency_sum += latency_ms
            self._max_latency = max(self._max_latency, latency_ms)

            if decision == PadDecision.BONA_FIDE:
                self._live += 1
            elif decision == PadDecision.PRESENTATION_ATTACK:
                self._spoof += 1
            elif decision == PadDecision.UNCERTAIN:
                self._uncertain += 1
            elif decision == PadDecision.PROCESSING_ERROR:
                self._error += 1
            elif decision == PadDecision.INSUFFICIENT_QUALITY:
                self._quality_skip += 1

    def set_pad_available(self, available: bool) -> None:
        """Update whether the MiniFASNet model is loaded."""
        with self._lock:
            self._pad_available = available

    def snapshot(self) -> LivenessMetrics:
        """Return a frozen metrics snapshot."""
        with self._lock:
            avg = self._latency_sum / max(1, self._total)
            return LivenessMetrics(
                total_evaluations=self._total,
                live_count=self._live,
                spoof_count=self._spoof,
                uncertain_count=self._uncertain,
                error_count=self._error,
                quality_skip_count=self._quality_skip,
                avg_latency_ms=avg,
                max_latency_ms=self._max_latency,
                pad_signal_available=self._pad_available,
            )

    def reset(self) -> None:
        """Reset all counters."""
        with self._lock:
            self._total = 0
            self._live = 0
            self._spoof = 0
            self._uncertain = 0
            self._error = 0
            self._quality_skip = 0
            self._latency_sum = 0.0
            self._max_latency = 0.0
