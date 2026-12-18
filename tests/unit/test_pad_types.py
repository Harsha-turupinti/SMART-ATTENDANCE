"""Unit tests for PadDecision enum (Phase 5)."""

import pytest

from app.core.types import LivenessState, PadDecision


class TestPadDecision:
    """Tests for the PadDecision enum."""

    def test_all_values_exist(self):
        """All expected PadDecision values are present."""
        assert PadDecision.BONA_FIDE.value == "bona_fide"
        assert PadDecision.PRESENTATION_ATTACK.value == "presentation_attack"
        assert PadDecision.UNCERTAIN.value == "uncertain"
        assert PadDecision.INSUFFICIENT_QUALITY.value == "insufficient_quality"
        assert PadDecision.PROCESSING_ERROR.value == "processing_error"

    def test_bona_fide_maps_to_live(self):
        assert PadDecision.BONA_FIDE.to_liveness_state() == LivenessState.LIVE

    def test_presentation_attack_maps_to_spoof(self):
        assert PadDecision.PRESENTATION_ATTACK.to_liveness_state() == LivenessState.SPOOF

    def test_uncertain_maps_to_uncertain(self):
        assert PadDecision.UNCERTAIN.to_liveness_state() == LivenessState.UNCERTAIN

    def test_insufficient_quality_maps_to_undetermined(self):
        assert PadDecision.INSUFFICIENT_QUALITY.to_liveness_state() == LivenessState.UNDETERMINED

    def test_processing_error_maps_to_error(self):
        assert PadDecision.PROCESSING_ERROR.to_liveness_state() == LivenessState.ERROR

    def test_string_representation(self):
        """PadDecision str() returns the value string."""
        assert str(PadDecision.BONA_FIDE) == "bona_fide"
        assert str(PadDecision.PRESENTATION_ATTACK) == "presentation_attack"

    def test_all_values_map_to_liveness_state(self):
        """Every PadDecision value has a valid LivenessState mapping."""
        for decision in PadDecision:
            state = decision.to_liveness_state()
            assert isinstance(state, LivenessState)
