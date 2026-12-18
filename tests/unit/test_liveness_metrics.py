"""Unit tests for LivenessMetricsTracker (Phase 5)."""

import pytest

from app.core.types import PadDecision
from app.liveness.metrics import LivenessMetrics, LivenessMetricsTracker


class TestLivenessMetricsTracker:
    """Tests for the thread-safe liveness metrics tracker."""

    def test_initial_snapshot_is_zeroed(self):
        """Fresh tracker has zero counters."""
        tracker = LivenessMetricsTracker()
        snapshot = tracker.snapshot()
        assert snapshot.total_evaluations == 0
        assert snapshot.live_count == 0
        assert snapshot.spoof_count == 0
        assert snapshot.uncertain_count == 0
        assert snapshot.error_count == 0
        assert snapshot.quality_skip_count == 0
        assert snapshot.avg_latency_ms == 0.0
        assert snapshot.max_latency_ms == 0.0

    def test_record_live(self):
        tracker = LivenessMetricsTracker()
        tracker.record_evaluation(PadDecision.BONA_FIDE, 5.0)
        snapshot = tracker.snapshot()
        assert snapshot.total_evaluations == 1
        assert snapshot.live_count == 1

    def test_record_spoof(self):
        tracker = LivenessMetricsTracker()
        tracker.record_evaluation(PadDecision.PRESENTATION_ATTACK, 3.0)
        snapshot = tracker.snapshot()
        assert snapshot.spoof_count == 1

    def test_record_uncertain(self):
        tracker = LivenessMetricsTracker()
        tracker.record_evaluation(PadDecision.UNCERTAIN, 4.0)
        snapshot = tracker.snapshot()
        assert snapshot.uncertain_count == 1

    def test_record_error(self):
        tracker = LivenessMetricsTracker()
        tracker.record_evaluation(PadDecision.PROCESSING_ERROR, 1.0)
        snapshot = tracker.snapshot()
        assert snapshot.error_count == 1

    def test_record_quality_skip(self):
        tracker = LivenessMetricsTracker()
        tracker.record_evaluation(PadDecision.INSUFFICIENT_QUALITY, 0.5)
        snapshot = tracker.snapshot()
        assert snapshot.quality_skip_count == 1

    def test_latency_tracking(self):
        tracker = LivenessMetricsTracker()
        tracker.record_evaluation(PadDecision.BONA_FIDE, 5.0)
        tracker.record_evaluation(PadDecision.BONA_FIDE, 10.0)
        tracker.record_evaluation(PadDecision.BONA_FIDE, 15.0)
        snapshot = tracker.snapshot()
        assert snapshot.avg_latency_ms == 10.0
        assert snapshot.max_latency_ms == 15.0

    def test_multiple_decisions(self):
        tracker = LivenessMetricsTracker()
        tracker.record_evaluation(PadDecision.BONA_FIDE, 5.0)
        tracker.record_evaluation(PadDecision.PRESENTATION_ATTACK, 3.0)
        tracker.record_evaluation(PadDecision.UNCERTAIN, 4.0)
        snapshot = tracker.snapshot()
        assert snapshot.total_evaluations == 3
        assert snapshot.live_count == 1
        assert snapshot.spoof_count == 1
        assert snapshot.uncertain_count == 1

    def test_reset(self):
        tracker = LivenessMetricsTracker()
        tracker.record_evaluation(PadDecision.BONA_FIDE, 5.0)
        tracker.reset()
        snapshot = tracker.snapshot()
        assert snapshot.total_evaluations == 0

    def test_set_pad_available(self):
        tracker = LivenessMetricsTracker()
        assert tracker.snapshot().pad_signal_available is False
        tracker.set_pad_available(True)
        assert tracker.snapshot().pad_signal_available is True
