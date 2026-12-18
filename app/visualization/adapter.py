"""Pipeline result adapter — maps PipelineResult to StudentOverlay list.

This is the ONLY place in the visualization layer that reads AI results.
All mapping is read-only: no thresholds, no decisions, no AI logic.

The adapter consumes:
  - result.tracks              → person bounding boxes
  - result.faces               → face bounding boxes
  - result.security_statuses   → already-resolved security/liveness state
  - result.recognition_results → student identity
  - result.evidences           → evidence overall state
  - attendance_engine.get_all_records() → attendance state per student

It produces:
  - list[StudentOverlay]  → fed to ClassroomDemoRenderer
  - ClassSummary          → fed to ClassSummaryPanel
"""

from __future__ import annotations

import logging
from typing import Optional, TYPE_CHECKING

from app.core.contracts import (
    BoundingBox,
    Evidence,
    FaceDetection,
    LivenessResult,
    RecognitionResult,
    TemporalLivenessObservation,
    DetectionSecurityStatus,
)
from app.core.types import (
    DetectionSecurityState,
    EvidenceOverallState,
    FaceQualityLevel,
    RecognitionState,
    StudentAttendanceState,
    TrackId,
)
from app.visualization.types import (
    COLOR_BLOCKED,
    COLOR_FACE_BOX,
    COLOR_LIVE,
    COLOR_NOT_LIVE,
    COLOR_PERSON_BOX,
    COLOR_PRESENT,
    COLOR_VERIFYING,
    COLOR_VERIFYING_ATT,
    AttendanceLabel,
    ClassSummary,
    DebugInfo,
    LivenessLabel,
    StudentOverlay,
)

if TYPE_CHECKING:
    from app.pipeline.pipeline import PipelineResult
    from app.attendance.engine import ProductionAttendanceEngine

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Liveness state → UI label + color
# ---------------------------------------------------------------------------

_LIVENESS_UI: dict[DetectionSecurityState, tuple[str, tuple[int, int, int]]] = {
    DetectionSecurityState.LIVE:                 (LivenessLabel.LIVE,      COLOR_LIVE),
    DetectionSecurityState.NOT_LIVE:             (LivenessLabel.NOT_LIVE,  COLOR_NOT_LIVE),
    DetectionSecurityState.PAD_PENDING:          (LivenessLabel.VERIFYING, COLOR_VERIFYING),
    DetectionSecurityState.UNCERTAIN:            (LivenessLabel.VERIFYING, COLOR_VERIFYING),
    DetectionSecurityState.QUALITY_INSUFFICIENT: (LivenessLabel.VERIFYING, COLOR_VERIFYING),
    DetectionSecurityState.PAD_ERROR:            (LivenessLabel.VERIFYING, COLOR_VERIFYING),
    DetectionSecurityState.NO_FACE:              ("", COLOR_PERSON_BOX),
}


def _security_to_liveness_ui(
    state: DetectionSecurityState,
) -> tuple[str, tuple[int, int, int]]:
    return _LIVENESS_UI.get(state, (LivenessLabel.VERIFYING, COLOR_VERIFYING))


# ---------------------------------------------------------------------------
# Security state → type classification label
# ---------------------------------------------------------------------------

_TYPE_LABELS: dict[DetectionSecurityState, str] = {
    DetectionSecurityState.LIVE:                 "LIVE PERSON",
    DetectionSecurityState.NOT_LIVE:             "SPOOF",
    DetectionSecurityState.PAD_PENDING:          "VERIFYING",
    DetectionSecurityState.UNCERTAIN:            "UNCERTAIN",
    DetectionSecurityState.QUALITY_INSUFFICIENT: "LOW QUALITY",
    DetectionSecurityState.PAD_ERROR:            "PAD ERROR",
    DetectionSecurityState.NO_FACE:              "NO FACE",
}


def _security_to_type_label(state: DetectionSecurityState) -> str:
    return _TYPE_LABELS.get(state, "UNCERTAIN")


# ---------------------------------------------------------------------------
# Recognition state → identity label
# ---------------------------------------------------------------------------

def _recognition_to_identity_label(rec_result) -> str:
    if rec_result is None:
        return "UNKNOWN"
    state = rec_result.state
    if state == RecognitionState.IDENTIFIED:
        return "KNOWN"
    if state == RecognitionState.CANDIDATE:
        return "CANDIDATE"
    if state == RecognitionState.AMBIGUOUS:
        return "AMBIGUOUS"
    return "UNKNOWN"


# ---------------------------------------------------------------------------
# Attendance state → UI label + color
# ---------------------------------------------------------------------------

def _attendance_state_to_ui(
    state: Optional[StudentAttendanceState],
) -> tuple[Optional[str], tuple[int, int, int]]:
    if state is None:
        return None, COLOR_VERIFYING_ATT
    if state in (
        StudentAttendanceState.PRESENT,
        StudentAttendanceState.TEMPORARILY_UNOBSERVED,
    ):
        return AttendanceLabel.PRESENT, COLOR_PRESENT
    if state in (
        StudentAttendanceState.VERIFYING,
        StudentAttendanceState.CANDIDATE,
        StudentAttendanceState.OBSERVED,
        StudentAttendanceState.INSUFFICIENT_EVIDENCE,
    ):
        return AttendanceLabel.VERIFYING, COLOR_VERIFYING_ATT
    if state == StudentAttendanceState.SPOOF_BLOCKED:
        return AttendanceLabel.BLOCKED, COLOR_BLOCKED
    if state == StudentAttendanceState.LEFT:
        return AttendanceLabel.LEFT, COLOR_PERSON_BOX
    return None, COLOR_VERIFYING_ATT


# ---------------------------------------------------------------------------
# BoundingBox → int tuple helper
# ---------------------------------------------------------------------------

def _bbox_to_ints(bbox: BoundingBox) -> tuple[int, int, int, int]:
    return (int(bbox.x1), int(bbox.y1), int(bbox.x2), int(bbox.y2))


# ---------------------------------------------------------------------------
# Adapter
# ---------------------------------------------------------------------------

class PipelineResultAdapter:
    """Converts a PipelineResult into per-student StudentOverlay objects.

    Call ``build_overlays()`` once per rendered frame.  Thread-safe (stateless).
    """

    def build_overlays(
        self,
        result: "PipelineResult",
        attendance_engine: Optional["ProductionAttendanceEngine"] = None,
        debug_mode: bool = False,
    ) -> tuple[list[StudentOverlay], ClassSummary]:
        """Build per-student overlays and class-level summary.

        Args:
            result:            PipelineResult from the current frame.
            attendance_engine: Live attendance engine (optional).
            debug_mode:        Whether to populate DebugInfo in each overlay.

        Returns:
            (overlays, summary) — list of StudentOverlay + ClassSummary.
        """

        # --- Index all AI results by track_id ---
        sec_by_tid: dict[TrackId, DetectionSecurityStatus] = {
            s.track_id: s for s in result.security_statuses
        }
        face_by_tid: dict[TrackId, FaceDetection] = {}
        for f in result.faces:
            if f.track_id is not None:
                face_by_tid[f.track_id] = f

        liveness_by_tid: dict[TrackId, LivenessResult] = {}
        for lr in result.liveness_results:
            if lr.track_id is not None:
                liveness_by_tid[lr.track_id] = lr

        temporal_by_tid: dict[TrackId, TemporalLivenessObservation] = {}
        for t in result.temporal_observations:
            if t.track_id is not None:
                temporal_by_tid[t.track_id] = t

        rec_by_tid: dict[TrackId, RecognitionResult] = {}
        for rr in result.recognition_results:
            if rr.track_id is not None:
                rec_by_tid[rr.track_id] = rr

        evidence_by_tid: dict[TrackId, Evidence] = {}
        for ev in result.evidences:
            if ev.track_id is not None:
                evidence_by_tid[ev.track_id] = ev

        # Attendance records (student_id → state)
        att_records: dict = {}
        if attendance_engine is not None:
            try:
                att_records = attendance_engine.get_all_records()
            except Exception:
                pass

        # student_id → StudentAttendanceState mapping from attendance records
        att_state_by_sid: dict[str, StudentAttendanceState] = {}
        for sid, rec in att_records.items():
            att_state_by_sid[str(sid)] = rec.state

        # --- Build per-track overlays ---
        overlays: list[StudentOverlay] = []

        for track in result.tracks:
            tid: TrackId = getattr(track, "track_id", None)
            if tid is None:
                continue

            person_bbox = _bbox_to_ints(track.bbox) if track.bbox else None

            face_det = face_by_tid.get(tid)
            face_bbox = _bbox_to_ints(face_det.bbox) if face_det else None

            sec_status = sec_by_tid.get(tid)
            if sec_status:
                liveness_label, liveness_color = _security_to_liveness_ui(sec_status.security_state)
            else:
                liveness_label, liveness_color = LivenessLabel.VERIFYING, COLOR_VERIFYING

            # Person box color mirrors liveness
            person_box_color = liveness_color if liveness_label else COLOR_PERSON_BOX

            # --- Identity ---
            rec_result = rec_by_tid.get(tid)
            display_name = "Unknown"
            is_identified = False
            student_id_str: Optional[str] = None
            identity_label = _recognition_to_identity_label(rec_result)

            if rec_result is not None:
                if rec_result.state == RecognitionState.IDENTIFIED and rec_result.student_name:
                    display_name = rec_result.student_name
                    is_identified = True
                    student_id_str = str(rec_result.student_id) if rec_result.student_id else None
                elif rec_result.state == RecognitionState.CANDIDATE and rec_result.student_name:
                    display_name = rec_result.student_name  # Show tentative name while verifying
                    student_id_str = str(rec_result.student_id) if rec_result.student_id else None

            # --- Type label ---
            type_label = _security_to_type_label(
                sec_status.security_state if sec_status else DetectionSecurityState.PAD_PENDING
            )

            # --- Scores (from DetectionSecurityStatus) ---
            ov_live_score: Optional[float] = None
            ov_spoof_score: Optional[float] = None
            if sec_status and sec_status.live_score is not None:
                ov_live_score = sec_status.live_score
                ov_spoof_score = sec_status.spoof_score

            # --- Attendance ---
            att_label: Optional[str] = None
            att_color = COLOR_VERIFYING_ATT
            att_state: Optional[StudentAttendanceState] = None

            if student_id_str and student_id_str in att_state_by_sid:
                att_state = att_state_by_sid[student_id_str]
                att_label, att_color = _attendance_state_to_ui(att_state)
            elif is_identified:
                # Identified but not yet in session records
                att_label, att_color = AttendanceLabel.VERIFYING, COLOR_VERIFYING_ATT

            # Spoof detected → show BLOCKED regardless of identity
            if liveness_label == LivenessLabel.NOT_LIVE:
                att_label, att_color = AttendanceLabel.BLOCKED, COLOR_BLOCKED

            # --- Debug info (only when debug mode active) ---
            dbg: Optional[DebugInfo] = None
            if debug_mode:
                dbg = self._build_debug_info(
                    tid=tid,
                    track=track,
                    sec_status=sec_status,
                    rec_result=rec_result,
                    liveness_result=liveness_by_tid.get(tid),
                    temporal_obs=temporal_by_tid.get(tid),
                    evidence=evidence_by_tid.get(tid),
                    att_state=att_state,
                    result=result,
                    face_det=face_det,
                )

            # Liveness shown if face is detected (don't show "VERIFYING" for bare person box with no face)
            show_liveness = liveness_label != "" and (
                face_det is not None or liveness_label in (LivenessLabel.LIVE, LivenessLabel.NOT_LIVE)
            )

            # [VIS] Diagnostic logging (DEBUG level — privacy-safe, no images or embeddings)
            if logger.isEnabledFor(logging.DEBUG):
                _score_str = (
                    f"live={ov_live_score:.2f} spoof={ov_spoof_score:.2f}"
                    if ov_live_score is not None else "scores=N/A"
                )
                _missing: list[str] = []
                if not face_det:
                    _missing.append("face_missing")
                if not sec_status:
                    _missing.append("sec_status_missing")
                if not rec_result:
                    _missing.append("rec_missing")
                _warn = (" WARNING: " + ",".join(_missing)) if _missing else ""
                logger.debug(
                    "[VIS] track=%s face=%s liveness=%s %s identity=%s student=%s att=%s%s",
                    tid,
                    "DETECTED" if face_det is not None else "NOT_DETECTED",
                    liveness_label or "NO_LABEL",
                    _score_str,
                    identity_label,
                    display_name,
                    att_label or "NOT_MARKED",
                    _warn,
                )

            overlays.append(StudentOverlay(
                track_id=tid,
                person_bbox=person_bbox,
                face_bbox=face_bbox,
                person_box_color=person_box_color,
                face_box_color=liveness_color if liveness_label else COLOR_FACE_BOX,
                display_name=display_name,
                is_identified=is_identified,
                identity_label=identity_label,
                liveness_label=liveness_label,
                liveness_color=liveness_color,
                show_liveness=show_liveness,
                type_label=type_label,
                live_score=ov_live_score,
                spoof_score=ov_spoof_score,
                face_detected=face_det is not None,
                attendance_label=att_label,
                attendance_color=att_color,
                debug_info=dbg,
            ))

        # --- Also add standalone face-only tracks (no person box) ---
        person_tids = {getattr(t, "track_id", None) for t in result.tracks}
        for face in result.faces:
            if face.track_id is None or face.track_id in person_tids:
                continue
            tid = face.track_id
            face_bbox = _bbox_to_ints(face.bbox)
            sec_status = sec_by_tid.get(tid)
            liveness_label, liveness_color = (
                _security_to_liveness_ui(sec_status.security_state)
                if sec_status else (LivenessLabel.VERIFYING, COLOR_VERIFYING)
            )
            rec_result = rec_by_tid.get(tid)
            display_name = "Unknown"
            is_identified = False
            if rec_result and rec_result.state == RecognitionState.IDENTIFIED and rec_result.student_name:
                display_name = rec_result.student_name
                is_identified = True
            identity_label = _recognition_to_identity_label(rec_result)
            type_label = _security_to_type_label(
                sec_status.security_state if sec_status else DetectionSecurityState.PAD_PENDING
            )
            ov_live_score = sec_status.live_score if sec_status else None
            ov_spoof_score = sec_status.spoof_score if sec_status else None

            att_label_face: Optional[str] = None
            att_color_face = COLOR_VERIFYING_ATT
            if liveness_label == LivenessLabel.NOT_LIVE:
                att_label_face, att_color_face = AttendanceLabel.BLOCKED, COLOR_BLOCKED

            overlays.append(StudentOverlay(
                track_id=tid,
                person_bbox=None,
                face_bbox=face_bbox,
                person_box_color=liveness_color,
                face_box_color=liveness_color,
                display_name=display_name,
                is_identified=is_identified,
                identity_label=identity_label,
                liveness_label=liveness_label,
                liveness_color=liveness_color,
                show_liveness=True,
                type_label=type_label,
                live_score=ov_live_score,
                spoof_score=ov_spoof_score,
                face_detected=True,
                attendance_label=att_label_face,
                attendance_color=att_color_face,
            ))

        # --- Build class summary ---
        summary = self._build_summary(overlays, att_records, attendance_engine)

        return overlays, summary

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _build_debug_info(
        self,
        tid: TrackId,
        track,
        sec_status: Optional[DetectionSecurityStatus],
        rec_result: Optional[RecognitionResult],
        liveness_result: Optional[LivenessResult],
        temporal_obs: Optional[TemporalLivenessObservation],
        evidence: Optional[Evidence],
        att_state: Optional[StudentAttendanceState],
        result,
        face_det: Optional[FaceDetection],
    ) -> DebugInfo:
        dbg = DebugInfo(track_id=int(tid))

        # Track
        dbg.track_state = str(getattr(track, "track_state", ""))
        dbg.track_age = int(getattr(track, "age", 0))
        dbg.track_hits = int(getattr(track, "hits", 0))

        # Face quality (from FaceQualityResult on qualities list)
        qual = None
        for q in result.qualities:
            # qualities list is parallel to faces list; try matching by face track
            if face_det and getattr(q, "track_id", None) == face_det.track_id:
                qual = q
                break
        if qual is None and result.qualities:
            # Fallback: find by index
            for i, f in enumerate(result.faces):
                if f.track_id == tid and i < len(result.qualities):
                    qual = result.qualities[i]
                    break

        if qual is not None:
            dbg.face_quality_level = str(getattr(qual, "level", ""))
            dbg.face_quality_score = float(getattr(qual, "score", 0.0))
            dbg.face_size = float(getattr(qual, "face_size", 0.0))
            dbg.yaw = float(getattr(qual, "yaw", 0.0))
            dbg.pitch = float(getattr(qual, "pitch", 0.0))
            dbg.blur_state = str(getattr(qual, "blur_state", ""))
            dbg.exposure_state = str(getattr(qual, "exposure_state", ""))

        # Passive PAD (from liveness_result)
        if liveness_result:
            dbg.passive_pad_decision = str(getattr(liveness_result, "decision", ""))
            dbg.passive_pad_live_score = float(getattr(liveness_result, "score", 0.0))
            dbg.passive_pad_spoof_score = round(max(0.0, 1.0 - dbg.passive_pad_live_score), 3)
            dbg.passive_pad_state = str(getattr(liveness_result, "state", ""))

        # Temporal PAD
        if temporal_obs:
            dbg.temporal_state = str(getattr(temporal_obs, "state", ""))
            dbg.temporal_live_score = float(getattr(temporal_obs, "temporal_live_score", 0.0))
            dbg.temporal_spoof_score = float(getattr(temporal_obs, "temporal_spoof_score", 0.0))
            dbg.temporal_obs_count = int(getattr(temporal_obs, "observation_count", 0))
            dbg.temporal_window_s = float(getattr(temporal_obs, "window_duration_s", 0.0))

        # Security state
        if sec_status:
            dbg.security_state = str(sec_status.security_state)

        # Recognition
        if rec_result:
            dbg.recognition_state = str(rec_result.state)
            dbg.recognition_student_id = str(rec_result.student_id or "")
            dbg.recognition_similarity = float(rec_result.similarity)
            dbg.recognition_margin = float(rec_result.margin)

        # Evidence
        if evidence:
            dbg.evidence_overall_state = str(getattr(evidence, "overall_state", ""))
            dbg.attendance_eligible = bool(getattr(evidence, "attendance_eligible", False))

        # Attendance
        if att_state:
            dbg.student_attendance_state = str(att_state)

        return dbg

    def _build_summary(
        self,
        overlays: list[StudentOverlay],
        att_records: dict,
        attendance_engine,
    ) -> ClassSummary:
        summary = ClassSummary(total=len(overlays))

        for ov in overlays:
            if ov.liveness_label == LivenessLabel.LIVE:
                summary.live += 1
            elif ov.liveness_label == LivenessLabel.NOT_LIVE:
                summary.not_live += 1
            else:
                summary.verifying += 1

            if ov.attendance_label == AttendanceLabel.PRESENT:
                summary.present += 1
            elif ov.attendance_label == AttendanceLabel.BLOCKED:
                summary.blocked += 1

            if not ov.is_identified:
                summary.unknown_identity += 1

        # Session info
        if attendance_engine is not None:
            try:
                summary.session_id = attendance_engine.active_session_id or ""
                session = getattr(attendance_engine, "_active_session", None)
                if session:
                    summary.mode = getattr(session.mode, "value", "QUICK").upper()
                    summary.session_state = str(getattr(session, "state", "ACTIVE")).upper()
            except Exception:
                pass

        return summary
