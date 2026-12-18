"""Person lifecycle state machine.

Defines valid state transitions for tracked persons. Every transition is
explicit — no invalid state jumps are possible. Transitions are logged
for debugging and auditing.
"""

from __future__ import annotations

import logging
from typing import Optional

from app.core.exceptions import InvalidStateTransition
from app.core.types import PersonState

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Transition table
# ---------------------------------------------------------------------------

# Mapping: current_state → set of allowed target states
VALID_TRANSITIONS: dict[PersonState, set[PersonState]] = {
    PersonState.NEW: {
        PersonState.TRACKING,
        PersonState.LOST,
    },
    PersonState.TRACKING: {
        PersonState.FACE_DETECTED,
        PersonState.LOST,
    },
    PersonState.FACE_DETECTED: {
        PersonState.QUALITY_CHECK,
        PersonState.LOST,
    },
    PersonState.QUALITY_CHECK: {
        PersonState.LOW_QUALITY,
        PersonState.LIVENESS_PENDING,
        PersonState.LOST,
    },
    PersonState.LOW_QUALITY: {
        PersonState.QUALITY_CHECK,  # retry with new frame
        PersonState.LOST,
    },
    PersonState.LIVENESS_PENDING: {
        PersonState.LIVENESS_EVALUATING,
        PersonState.LOST,
    },
    PersonState.LIVENESS_EVALUATING: {
        PersonState.LIVE_CANDIDATE,
        PersonState.SPOOF_SUSPECTED,
        PersonState.LIVENESS_PENDING,  # insufficient evidence → retry
        PersonState.LOST,
    },
    PersonState.LIVE_CANDIDATE: {
        PersonState.LIVE_CONFIRMED,
        PersonState.SPOOF_SUSPECTED,
        PersonState.LIVENESS_PENDING,  # evidence degraded
        PersonState.LOST,
    },
    PersonState.LIVE_CONFIRMED: {
        PersonState.IDENTITY_PENDING,
        PersonState.SPOOF_SUSPECTED,  # late spoof detection
        PersonState.LOST,
    },
    PersonState.IDENTITY_PENDING: {
        PersonState.IDENTITY_CONFIRMED,
        PersonState.UNKNOWN,
        PersonState.REVIEW_REQUIRED,
        PersonState.LOST,
    },
    PersonState.IDENTITY_CONFIRMED: {
        PersonState.ATTENDANCE_MARKED,
        PersonState.REVIEW_REQUIRED,  # evidence contradicts
        PersonState.LOST,
    },
    PersonState.ATTENDANCE_MARKED: {
        PersonState.MONITORING,  # continuous mode
        PersonState.LOST,
    },
    PersonState.SPOOF_SUSPECTED: {
        PersonState.REVIEW_REQUIRED,
        PersonState.LOST,
    },
    PersonState.UNKNOWN: {
        PersonState.REVIEW_REQUIRED,
        PersonState.TRACKING,  # re-attempt
        PersonState.LOST,
    },
    PersonState.REVIEW_REQUIRED: {
        PersonState.TRACKING,  # manual override → re-process
        PersonState.LOST,
    },
    PersonState.MONITORING: {
        PersonState.ATTENDANCE_MARKED,  # re-confirmed
        PersonState.REVIEW_REQUIRED,    # anomaly
        PersonState.LOST,
    },
    PersonState.LOST: {
        PersonState.TRACKING,  # re-appeared
    },
}


# ---------------------------------------------------------------------------
# State Machine
# ---------------------------------------------------------------------------


class StateMachine:
    """Manages the lifecycle state of a single tracked person.

    Usage::

        sm = StateMachine()
        sm.transition(PersonState.TRACKING)
        sm.transition(PersonState.FACE_DETECTED)
        print(sm.state)  # PersonState.FACE_DETECTED

    Invalid transitions raise ``InvalidStateTransition``.
    """

    def __init__(
        self,
        initial_state: PersonState = PersonState.NEW,
        track_id: Optional[int] = None,
    ) -> None:
        self._state = initial_state
        self._track_id = track_id
        self._history: list[tuple[PersonState, PersonState]] = []

    @property
    def state(self) -> PersonState:
        """Current state."""
        return self._state

    @property
    def history(self) -> list[tuple[PersonState, PersonState]]:
        """List of (from_state, to_state) transitions that have occurred."""
        return list(self._history)

    def can_transition(self, target: PersonState) -> bool:
        """Check whether a transition to ``target`` is valid from current state."""
        allowed = VALID_TRANSITIONS.get(self._state, set())
        return target in allowed

    def transition(self, target: PersonState) -> PersonState:
        """Transition to a new state.

        Args:
            target: The desired target state.

        Returns:
            The new current state.

        Raises:
            InvalidStateTransition: If the transition is not permitted.
        """
        if not self.can_transition(target):
            raise InvalidStateTransition(
                current_state=self._state.value,
                target_state=target.value,
            )

        previous = self._state
        self._state = target
        self._history.append((previous, target))

        logger.debug(
            "State transition: %s → %s (track_id=%s)",
            previous.value,
            target.value,
            self._track_id,
        )

        return self._state

    def get_valid_transitions(self) -> set[PersonState]:
        """Return the set of states reachable from the current state."""
        return VALID_TRANSITIONS.get(self._state, set()).copy()

    def reset(self, state: PersonState = PersonState.NEW) -> None:
        """Reset the state machine.

        Args:
            state: The state to reset to. Defaults to NEW.
        """
        self._state = state
        self._history.clear()
