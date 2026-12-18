"""Unit tests for core type definitions."""

from app.core.types import (
    AttackType,
    AttendanceMode,
    AttendanceStatus,
    DeviceType,
    FaceQualityLevel,
    LivenessState,
    PersonState,
    SignalName,
    StudentId,
    TrackId,
)


class TestPersonState:
    """PersonState enum tests."""

    def test_all_states_exist(self) -> None:
        """Verify all 17 states are defined."""
        assert len(PersonState) == 17

    def test_states_are_strings(self) -> None:
        """PersonState values should be lowercase strings for serialization."""
        for state in PersonState:
            assert isinstance(state.value, str)
            assert state.value == state.value.lower()

    def test_key_states(self) -> None:
        """Critical states must exist."""
        assert PersonState.NEW is not None
        assert PersonState.TRACKING is not None
        assert PersonState.LIVE_CONFIRMED is not None
        assert PersonState.IDENTITY_CONFIRMED is not None
        assert PersonState.ATTENDANCE_MARKED is not None
        assert PersonState.SPOOF_SUSPECTED is not None
        assert PersonState.REVIEW_REQUIRED is not None
        assert PersonState.UNKNOWN is not None
        assert PersonState.LOST is not None


class TestIdentityTypes:
    """Track ID and Student ID must be distinct types."""

    def test_track_id_is_int_based(self) -> None:
        tid = TrackId(42)
        assert tid == 42

    def test_student_id_is_str_based(self) -> None:
        sid = StudentId("STU_2026_00123")
        assert sid == "STU_2026_00123"

    def test_track_id_and_student_id_are_conceptually_separate(self) -> None:
        """Track IDs are int-based, Student IDs are str-based.
        NewType is a static analysis tool — at runtime we verify the
        underlying types are fundamentally different."""
        tid = TrackId(1)
        sid = StudentId("STU_001")
        # Underlying types must differ (int vs str)
        assert type(tid) is int
        assert type(sid) is str
        # A track ID should never be used as a student ID format
        assert isinstance(tid, int)
        assert isinstance(sid, str)


class TestLivenessState:
    def test_all_states(self) -> None:
        assert LivenessState.UNDETERMINED is not None
        assert LivenessState.LIVE is not None
        assert LivenessState.SPOOF is not None
        assert LivenessState.UNCERTAIN is not None
        assert LivenessState.ERROR is not None


class TestAttendanceStatus:
    def test_fail_safe_states_exist(self) -> None:
        """UNKNOWN and REVIEW_REQUIRED must exist for fail-safe design."""
        assert AttendanceStatus.UNKNOWN is not None
        assert AttendanceStatus.REVIEW_REQUIRED is not None
        assert AttendanceStatus.PRESENT is not None
        assert AttendanceStatus.ABSENT is not None


class TestAttackType:
    def test_known_attacks(self) -> None:
        assert AttackType.PRINT is not None
        assert AttackType.REPLAY is not None
        assert AttackType.MASK_3D is not None
        assert AttackType.DEEPFAKE is not None
        assert AttackType.NONE is not None


class TestSignalName:
    def test_all_signals(self) -> None:
        assert len(SignalName) >= 8
        assert SignalName.PASSIVE_PAD is not None
        assert SignalName.TEMPORAL_PAD is not None
        assert SignalName.MOTION is not None
        assert SignalName.ACTIVE_CHALLENGE is not None
