"""Unit tests for the person lifecycle state machine."""

import pytest

from app.core.exceptions import InvalidStateTransition
from app.core.state import VALID_TRANSITIONS, StateMachine
from app.core.types import PersonState


class TestStateMachineTransitions:
    """Test valid and invalid state transitions."""

    def test_initial_state(self) -> None:
        sm = StateMachine()
        assert sm.state == PersonState.NEW

    def test_custom_initial_state(self) -> None:
        sm = StateMachine(initial_state=PersonState.TRACKING)
        assert sm.state == PersonState.TRACKING

    def test_new_to_tracking(self) -> None:
        sm = StateMachine()
        sm.transition(PersonState.TRACKING)
        assert sm.state == PersonState.TRACKING

    def test_full_happy_path(self) -> None:
        """Walk through the complete happy path: NEW → ATTENDANCE_MARKED."""
        sm = StateMachine()
        sm.transition(PersonState.TRACKING)
        sm.transition(PersonState.FACE_DETECTED)
        sm.transition(PersonState.QUALITY_CHECK)
        sm.transition(PersonState.LIVENESS_PENDING)
        sm.transition(PersonState.LIVENESS_EVALUATING)
        sm.transition(PersonState.LIVE_CANDIDATE)
        sm.transition(PersonState.LIVE_CONFIRMED)
        sm.transition(PersonState.IDENTITY_PENDING)
        sm.transition(PersonState.IDENTITY_CONFIRMED)
        sm.transition(PersonState.ATTENDANCE_MARKED)
        assert sm.state == PersonState.ATTENDANCE_MARKED

    def test_continuous_monitoring_path(self) -> None:
        """After attendance marked, transition to monitoring (continuous mode)."""
        sm = StateMachine(initial_state=PersonState.ATTENDANCE_MARKED)
        sm.transition(PersonState.MONITORING)
        assert sm.state == PersonState.MONITORING

    def test_monitoring_re_confirmation(self) -> None:
        """Monitoring can re-confirm attendance."""
        sm = StateMachine(initial_state=PersonState.MONITORING)
        sm.transition(PersonState.ATTENDANCE_MARKED)
        assert sm.state == PersonState.ATTENDANCE_MARKED

    def test_spoof_detection_path(self) -> None:
        """Spoof detection during liveness evaluation."""
        sm = StateMachine()
        sm.transition(PersonState.TRACKING)
        sm.transition(PersonState.FACE_DETECTED)
        sm.transition(PersonState.QUALITY_CHECK)
        sm.transition(PersonState.LIVENESS_PENDING)
        sm.transition(PersonState.LIVENESS_EVALUATING)
        sm.transition(PersonState.SPOOF_SUSPECTED)
        sm.transition(PersonState.REVIEW_REQUIRED)
        assert sm.state == PersonState.REVIEW_REQUIRED

    def test_low_quality_retry(self) -> None:
        """Low quality face can retry quality check."""
        sm = StateMachine()
        sm.transition(PersonState.TRACKING)
        sm.transition(PersonState.FACE_DETECTED)
        sm.transition(PersonState.QUALITY_CHECK)
        sm.transition(PersonState.LOW_QUALITY)
        sm.transition(PersonState.QUALITY_CHECK)  # retry
        sm.transition(PersonState.LIVENESS_PENDING)
        assert sm.state == PersonState.LIVENESS_PENDING

    def test_lost_and_re_appear(self) -> None:
        """Lost track can re-appear."""
        sm = StateMachine()
        sm.transition(PersonState.TRACKING)
        sm.transition(PersonState.LOST)
        sm.transition(PersonState.TRACKING)  # re-appeared
        assert sm.state == PersonState.TRACKING

    def test_unknown_to_review(self) -> None:
        """Unknown identity leads to review."""
        sm = StateMachine(initial_state=PersonState.IDENTITY_PENDING)
        sm.transition(PersonState.UNKNOWN)
        sm.transition(PersonState.REVIEW_REQUIRED)
        assert sm.state == PersonState.REVIEW_REQUIRED

    def test_late_spoof_detection(self) -> None:
        """Spoof detected even after live confirmation."""
        sm = StateMachine(initial_state=PersonState.LIVE_CONFIRMED)
        sm.transition(PersonState.SPOOF_SUSPECTED)
        assert sm.state == PersonState.SPOOF_SUSPECTED

    def test_evidence_contradiction(self) -> None:
        """Confirmed identity can be sent to review if evidence contradicts."""
        sm = StateMachine(initial_state=PersonState.IDENTITY_CONFIRMED)
        sm.transition(PersonState.REVIEW_REQUIRED)
        assert sm.state == PersonState.REVIEW_REQUIRED


class TestInvalidTransitions:
    """Test that invalid transitions are rejected."""

    def test_new_to_attendance_rejected(self) -> None:
        """Cannot jump from NEW to ATTENDANCE_MARKED."""
        sm = StateMachine()
        with pytest.raises(InvalidStateTransition) as exc_info:
            sm.transition(PersonState.ATTENDANCE_MARKED)
        assert "new" in str(exc_info.value).lower()
        assert "attendance_marked" in str(exc_info.value).lower()

    def test_new_to_live_confirmed_rejected(self) -> None:
        """Cannot skip to LIVE_CONFIRMED from NEW."""
        sm = StateMachine()
        with pytest.raises(InvalidStateTransition):
            sm.transition(PersonState.LIVE_CONFIRMED)

    def test_attendance_to_new_rejected(self) -> None:
        """Cannot go back to NEW from ATTENDANCE_MARKED."""
        sm = StateMachine(initial_state=PersonState.ATTENDANCE_MARKED)
        with pytest.raises(InvalidStateTransition):
            sm.transition(PersonState.NEW)

    def test_tracking_to_identity_rejected(self) -> None:
        """Cannot skip to identity from tracking."""
        sm = StateMachine(initial_state=PersonState.TRACKING)
        with pytest.raises(InvalidStateTransition):
            sm.transition(PersonState.IDENTITY_CONFIRMED)

    def test_state_unchanged_after_invalid(self) -> None:
        """State remains unchanged after a failed transition."""
        sm = StateMachine()
        try:
            sm.transition(PersonState.ATTENDANCE_MARKED)
        except InvalidStateTransition:
            pass
        assert sm.state == PersonState.NEW


class TestStateMachineUtilities:
    """Test helper methods."""

    def test_can_transition(self) -> None:
        sm = StateMachine()
        assert sm.can_transition(PersonState.TRACKING) is True
        assert sm.can_transition(PersonState.ATTENDANCE_MARKED) is False

    def test_get_valid_transitions(self) -> None:
        sm = StateMachine()
        valid = sm.get_valid_transitions()
        assert PersonState.TRACKING in valid
        assert PersonState.LOST in valid
        assert PersonState.ATTENDANCE_MARKED not in valid

    def test_history(self) -> None:
        sm = StateMachine()
        sm.transition(PersonState.TRACKING)
        sm.transition(PersonState.FACE_DETECTED)
        history = sm.history
        assert len(history) == 2
        assert history[0] == (PersonState.NEW, PersonState.TRACKING)
        assert history[1] == (PersonState.TRACKING, PersonState.FACE_DETECTED)

    def test_reset(self) -> None:
        sm = StateMachine()
        sm.transition(PersonState.TRACKING)
        sm.reset()
        assert sm.state == PersonState.NEW
        assert len(sm.history) == 0

    def test_reset_to_custom_state(self) -> None:
        sm = StateMachine()
        sm.reset(PersonState.LOST)
        assert sm.state == PersonState.LOST


class TestTransitionTableCompleteness:
    """Verify the transition table covers all states."""

    def test_every_state_has_entry(self) -> None:
        """Every PersonState must have an entry in VALID_TRANSITIONS."""
        for state in PersonState:
            assert state in VALID_TRANSITIONS, (
                f"State {state} missing from VALID_TRANSITIONS"
            )

    def test_every_state_can_reach_lost(self) -> None:
        """Every state except LOST itself should be able to reach LOST
        (person can disappear from any state)."""
        for state in PersonState:
            if state == PersonState.LOST:
                continue
            targets = VALID_TRANSITIONS.get(state, set())
            assert PersonState.LOST in targets, (
                f"State {state} cannot transition to LOST"
            )

    def test_lost_can_recover(self) -> None:
        """LOST must be able to transition back to TRACKING."""
        assert PersonState.TRACKING in VALID_TRANSITIONS[PersonState.LOST]
