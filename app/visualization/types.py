"""Visualization data models — per-student overlay structs.

These are pure data containers produced by PipelineResultAdapter and
consumed by ClassroomDemoRenderer.  No AI logic lives here.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

from app.core.types import TrackId


# ---------------------------------------------------------------------------
# Color palette (BGR — OpenCV convention)
# ---------------------------------------------------------------------------

COLOR_LIVE       = (60, 220, 80)      # Bright green
COLOR_NOT_LIVE   = (50, 50, 230)      # Bright red
COLOR_VERIFYING  = (40, 190, 255)     # Amber/orange
COLOR_UNKNOWN    = (160, 160, 160)    # Neutral gray
COLOR_PRESENT    = (60, 220, 80)      # Matches LIVE green
COLOR_BLOCKED    = (50, 50, 230)      # Matches NOT_LIVE red
COLOR_VERIFYING_ATT = (40, 190, 255)  # Amber
COLOR_PERSON_BOX = (100, 100, 100)    # Default person box gray
COLOR_FACE_BOX   = (200, 200, 200)    # Light gray face box


class LivenessLabel:
    """Constants for liveness display labels."""
    LIVE      = "LIVE"
    NOT_LIVE  = "NOT LIVE"
    VERIFYING = "VERIFYING"


class AttendanceLabel:
    """Constants for attendance display labels."""
    PRESENT  = "PRESENT"
    VERIFYING = "VERIFYING"
    BLOCKED  = "ATTENDANCE BLOCKED"
    LEFT     = "LEFT CLASS"


@dataclass
class DebugInfo:
    """Per-track debug information exposed only in Debug Mode."""
    track_id: int = 0
    track_state: str = ""
    track_age: int = 0
    track_hits: int = 0
    face_quality_level: str = ""
    face_quality_score: float = 0.0
    face_size: float = 0.0
    yaw: float = 0.0
    pitch: float = 0.0
    blur_state: str = ""
    exposure_state: str = ""
    # Passive PAD
    passive_pad_decision: str = ""
    passive_pad_live_score: float = 0.0
    passive_pad_spoof_score: float = 0.0
    passive_pad_state: str = ""
    # Temporal PAD
    temporal_state: str = ""
    temporal_live_score: float = 0.0
    temporal_spoof_score: float = 0.0
    temporal_obs_count: int = 0
    temporal_window_s: float = 0.0
    # Recognition
    recognition_state: str = ""
    recognition_student_id: str = ""
    recognition_similarity: float = 0.0
    recognition_margin: float = 0.0
    # Security / evidence
    security_state: str = ""
    evidence_overall_state: str = ""
    attendance_eligible: bool = False
    # Attendance
    student_attendance_state: str = ""
    # Extra
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class StudentOverlay:
    """All rendering data for one tracked student.

    Built once per frame by PipelineResultAdapter, consumed by the renderer.
    No AI decisions are made inside the renderer — it only reads this struct.
    """

    track_id: TrackId

    # Bounding boxes
    person_bbox: Optional[tuple[int, int, int, int]] = None  # (x1,y1,x2,y2)
    face_bbox:   Optional[tuple[int, int, int, int]] = None

    # Person box color (driven by liveness state — changes the box border color)
    person_box_color: tuple[int, int, int] = COLOR_PERSON_BOX
    face_box_color:   tuple[int, int, int] = COLOR_FACE_BOX

    # Identity
    display_name: str = "Unknown"
    is_identified: bool = False
    identity_label: str = "UNKNOWN"   # "KNOWN" / "UNKNOWN" / "AMBIGUOUS"

    # Liveness
    liveness_label: str = LivenessLabel.VERIFYING
    liveness_color: tuple[int, int, int] = COLOR_VERIFYING
    show_liveness:  bool = True

    # Type classification (derived from security state)
    type_label: str = "UNCERTAIN"     # "LIVE PERSON" / "SPOOF" / "UNCERTAIN" / "NO FACE"

    # Scores (raw from PAD pipeline — None when not yet available)
    live_score:  Optional[float] = None
    spoof_score: Optional[float] = None

    # Face presence flag
    face_detected: bool = False

    # Attendance
    attendance_label: Optional[str] = None   # None = no attendance label shown
    attendance_color: tuple[int, int, int] = COLOR_VERIFYING_ATT

    # Debug extras (populated only when Debug Mode is active)
    debug_info: Optional[DebugInfo] = None

    # Placement hint set by LabelPlacementEngine
    label_anchor: Optional[tuple[int, int]] = None  # (x, y) top-left of label block


@dataclass
class ClassSummary:
    """Frame-level classroom summary for the summary panel."""
    total: int = 0
    live: int = 0
    not_live: int = 0
    verifying: int = 0
    present: int = 0
    blocked: int = 0
    unknown_identity: int = 0
    session_id: str = ""
    mode: str = "QUICK"
    session_state: str = "ACTIVE"
    # One-click attendance state (set by renderer controller)
    taking_attendance: bool = False
    attendance_elapsed_s: float = 0.0
    attendance_target_s: float = 15.0


@dataclass
class FrameRenderContext:
    """Full context passed to the renderer for a single frame."""
    image_bgr: Any                         # np.ndarray (H, W, 3) BGR
    overlays: list[StudentOverlay] = field(default_factory=list)
    summary: Optional[ClassSummary] = None
    frame_width: int = 0
    frame_height: int = 0
    display_fps: float = 0.0
    camera_live: bool = True
    mode: str = "DEMO"                     # "DEMO" or "DEBUG"
