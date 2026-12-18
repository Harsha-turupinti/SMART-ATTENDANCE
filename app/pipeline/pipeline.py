"""Processing pipeline skeleton.

Orchestrates the flow: Frame → Detection → Tracking → Face → Liveness →
Recognition → Evidence → Attendance.

In Phase 0 this runs with mock providers to validate the architecture.
Real providers are plugged in during Phases 1-10.
"""

from __future__ import annotations

import logging
import time
from typing import Any, Optional

from app.config.schema import AppConfig
from app.core.contracts import (
    AttendanceEvent,
    BoundingBox,
    DetectionSecurityStatus,
    Evidence,
    FaceDetection,
    FaceQuality,
    Frame,
    LivenessResult,
    PersonDetection,
    PersonTrack,
    RecognitionResult,
    TemporalLivenessObservation,
    Track,
)
from app.core.exceptions import PipelineError, PipelineNotInitializedError
from app.core.types import DetectionSecurityState, LivenessState, PadDecision, TemporalLivenessState, TrackId
from app.core.interfaces import (
    AttendanceEngine,
    CameraProvider,
    EvidenceEngine,
    FaceDetector,
    FaceQualityAnalyzer,
    LivenessProvider,
    PersonDetector,
    RecognitionProvider,
    Tracker,
    VisualizationProvider,
)
from app.monitoring.metrics import MetricsCollector
from app.temporal.provider import TemporalLivenessProvider

logger = logging.getLogger(__name__)


class PipelineResult:
    """Result of processing a single frame through the pipeline.

    Attributes:
        frame: The input frame.
        detections: Person detections.
        tracks: Active tracks.
        faces: Detected faces.
        qualities: Face quality assessments.
        liveness_results: Liveness evaluations.
        temporal_observations: Phase 6 temporal liveness assessments.
        recognition_results: Recognition results.
        evidences: Fused evidence objects.
        attendance_events: Attendance decisions made this frame.
    """

    __slots__ = (
        "frame",
        "detections",
        "tracks",
        "faces",
        "qualities",
        "liveness_results",
        "temporal_observations",
        "recognition_results",
        "evidences",
        "attendance_events",
        "security_statuses",
    )

    def __init__(self) -> None:
        self.frame: Optional[Frame] = None
        self.detections: list[PersonDetection] = []
        self.tracks: list[Track] | list[PersonTrack] = []
        self.faces: list[FaceDetection] = []
        self.qualities: list[FaceQuality] = []
        self.liveness_results: list[LivenessResult] = []
        self.temporal_observations: list[TemporalLivenessObservation] = []
        self.recognition_results: list[RecognitionResult] = []
        self.evidences: list[Evidence] = []
        self.attendance_events: list[AttendanceEvent] = []
        self.security_statuses: list[DetectionSecurityStatus] = []


class Pipeline:
    """Main processing pipeline that orchestrates all providers.

    The pipeline does NOT own provider creation — providers are injected
    via the constructor (created by factories in main.py).

    Usage::

        pipeline = Pipeline(
            config=config,
            camera=camera,
            detector=detector,
            tracker=tracker,
            ...
        )
        pipeline.initialize()
        result = pipeline.process_frame(frame)
        pipeline.shutdown()
    """

    def __init__(
        self,
        config: AppConfig,
        camera: CameraProvider,
        detector: PersonDetector,
        tracker: Tracker,
        face_detector: FaceDetector,
        face_quality: FaceQualityAnalyzer,
        liveness: LivenessProvider,
        recognition: RecognitionProvider,
        evidence_engine: EvidenceEngine,
        attendance_engine: AttendanceEngine,
        visualization: Optional[VisualizationProvider] = None,
        metrics: Optional[MetricsCollector] = None,
        temporal_provider: Optional[TemporalLivenessProvider] = None,
    ) -> None:
        self._config = config
        self._camera = camera
        self._detector = detector
        self._tracker = tracker
        self._face_detector = face_detector
        self._face_quality = face_quality
        self._liveness = liveness
        self._recognition = recognition
        self._evidence_engine = evidence_engine
        self._attendance_engine = attendance_engine
        self._visualization = visualization
        self._metrics = metrics or MetricsCollector()
        self._temporal = temporal_provider
        self._face_track_cache: dict[TrackId, tuple[BoundingBox, float]] = {}
        self._next_face_track_id: int = 100
        self._initialized = False

    @property
    def is_initialized(self) -> bool:
        return self._initialized

    def initialize(self) -> None:
        """Initialize all providers.

        Each provider's ``initialize()`` is called. If any fails, all
        previously initialized providers are shut down.
        """
        initialized: list[str] = []
        try:
            self._camera.initialize()
            initialized.append("camera")

            self._detector.initialize()
            initialized.append("detector")

            self._tracker.initialize()
            initialized.append("tracker")

            self._face_detector.initialize()
            initialized.append("face_detector")

            self._liveness.initialize()
            initialized.append("liveness")

            if self._temporal is not None:
                self._temporal.initialize()
                initialized.append("temporal")

            self._recognition.initialize()
            initialized.append("recognition")

            self._attendance_engine.initialize()
            initialized.append("attendance")

            self._initialized = True
            logger.info(
                "Pipeline initialized successfully (%d providers)",
                len(initialized),
            )

        except Exception as exc:
            logger.error(
                "Pipeline initialization failed at step %d: %s",
                len(initialized) + 1,
                exc,
            )
            # Roll back: shut down everything that was initialized
            self._rollback_shutdown(initialized)
            raise PipelineError(
                f"Pipeline initialization failed: {exc}"
            ) from exc

    def process_frame(self, frame: Frame) -> PipelineResult:
        """Process a single frame through the full pipeline.

        Args:
            frame: The input frame to process.

        Returns:
            PipelineResult with all intermediate and final results.

        Raises:
            PipelineNotInitializedError: If pipeline is not initialized.
        """
        if not self._initialized:
            raise PipelineNotInitializedError(
                "Pipeline.process_frame() called before initialize()"
            )

        result = PipelineResult()
        result.frame = frame
        self._metrics.tick("processing")
        self._metrics.increment("frames_processed")

        # --- Step 1: Person Detection ---
        try:
            with self._metrics.measure("detection"):
                result.detections = self._detector.detect(frame)
        except Exception as exc:
            logger.warning("Detection failed, continuing: %s", exc)
            result.detections = []

        # --- Step 2: Tracking ---
        try:
            with self._metrics.measure("tracking"):
                result.tracks = self._tracker.update(result.detections, frame)
            self._metrics._lock.acquire()
            self._metrics._counters["active_tracks"] = len(result.tracks)
            self._metrics._lock.release()
        except Exception as exc:
            logger.warning("Tracking failed, continuing: %s", exc)
            result.tracks = []

        # --- Step 3: Face Detection ---
        try:
            with self._metrics.measure("face_detection"):
                result.faces = self._face_detector.detect(
                    frame,
                    regions=result.tracks if result.tracks else None,
                )
        except Exception as exc:
            logger.warning("Face detection failed, continuing: %s", exc)
            result.faces = []

        # --- Step 3.5: Face-to-Track Association & Fallback Tracking ---
        now_mono = time.monotonic()
        # Prune stale entries from fallback face track cache (> 3.0s without detection)
        stale_face_tids = [
            tid for tid, (_, last_seen) in self._face_track_cache.items()
            if (now_mono - last_seen) > 3.0
        ]
        for tid in stale_face_tids:
            del self._face_track_cache[tid]

        person_tracks = [t for t in result.tracks if getattr(t, "track_id", None) is not None]
        updated_faces: list[FaceDetection] = []
        current_face_cache: dict[TrackId, tuple[BoundingBox, float]] = {}

        for face in result.faces:
            current_tid = face.track_id
            # Case 1: If face has no track_id, check if its center lies inside an active person track
            if current_tid is None and person_tracks:
                fb = face.bbox
                fc_x = (fb.x1 + fb.x2) / 2.0
                fc_y = (fb.y1 + fb.y2) / 2.0
                for pt in person_tracks:
                    pb = pt.bbox
                    if pb is not None and pb.x1 <= fc_x <= pb.x2 and pb.y1 <= fc_y <= pb.y2:
                        current_tid = pt.track_id
                        break

            # Case 2: Standalone face (no person track containing it) - track via IoU
            if current_tid is None:
                fb = face.bbox
                best_match_id = None
                best_match_iou = 0.25
                for prev_tid, (prev_bbox, _) in self._face_track_cache.items():
                    ix1 = max(fb.x1, prev_bbox.x1)
                    iy1 = max(fb.y1, prev_bbox.y1)
                    ix2 = min(fb.x2, prev_bbox.x2)
                    iy2 = min(fb.y2, prev_bbox.y2)
                    iw = max(0.0, ix2 - ix1)
                    ih = max(0.0, iy2 - iy1)
                    inter = iw * ih
                    a1 = max(1.0, (fb.x2 - fb.x1) * (fb.y2 - fb.y1))
                    a2 = max(1.0, (prev_bbox.x2 - prev_bbox.x1) * (prev_bbox.y2 - prev_bbox.y1))
                    union = a1 + a2 - inter
                    iou = inter / union if union > 0 else 0.0
                    if iou > best_match_iou:
                        best_match_iou = iou
                        best_match_id = prev_tid

                if best_match_id is not None:
                    current_tid = best_match_id
                else:
                    current_tid = TrackId(self._next_face_track_id)
                    self._next_face_track_id += 1

                current_face_cache[current_tid] = (face.bbox, now_mono)

            if current_tid != face.track_id:
                face = face.model_copy(update={"track_id": current_tid})
            elif current_tid is not None and current_tid in self._face_track_cache:
                current_face_cache[current_tid] = (face.bbox, now_mono)

            updated_faces.append(face)

        result.faces = updated_faces
        self._face_track_cache.update(current_face_cache)

        # --- Step 3.6: Active Track Determination & Expiration ---
        person_tids = {getattr(t, "track_id", None) for t in result.tracks if getattr(t, "track_id", None) is not None}
        active_tids = person_tids | set(self._face_track_cache.keys())
        if self._temporal is not None:
            buffered_tids = self._temporal._buffer.active_track_ids()
            for dead_tid in buffered_tids - active_tids:
                if dead_tid is not None:
                    self._temporal.expire_track(dead_tid)
        if hasattr(self._recognition, "prune_dead_tracks"):
            self._recognition.prune_dead_tracks(active_tids)
        if hasattr(self._evidence_engine, "prune_tracks"):
            self._evidence_engine.prune_tracks(active_tids)

        # --- Step 4: Face Quality + Liveness + Recognition per face ---
        # quality_by_tid allows Step 6.5 to look up by track_id instead of parallel list index.
        # Using a parallel index is fragile: if quality analysis raises for face[i], no quality
        # is appended, so face[i+1] would receive quality[i] (wrong track's quality).
        quality_by_tid: dict[TrackId, Any] = {}
        for face in result.faces:
            # Quality
            try:
                if hasattr(self._face_quality, "analyze_result"):
                    quality = self._face_quality.analyze_result(face, frame)
                else:
                    quality = self._face_quality.analyze(face, frame)
                result.qualities.append(quality)
                if face.track_id is not None:
                    quality_by_tid[face.track_id] = quality
            except Exception as exc:
                logger.warning("Quality analysis failed: %s", exc)
                continue

            # Liveness (PAD evaluates every detected face; returns INSUFFICIENT_QUALITY if unusable)
            liveness_result: Optional[LivenessResult] = None
            try:
                with self._metrics.measure("liveness"):
                    liveness_result = self._liveness.evaluate(
                        face, frame, quality
                    )
                if liveness_result is not None:
                    if getattr(liveness_result, "track_id", None) is None and face.track_id is not None:
                        liveness_result = liveness_result.model_copy(update={"track_id": face.track_id})
                    result.liveness_results.append(liveness_result)
            except Exception as exc:
                logger.warning("Liveness evaluation failed: %s", exc)

            # Phase 6: Temporal Liveness Observation & Evaluation
            t_obs = None
            if self._temporal is not None and face.track_id is not None and face.track_id in active_tids:
                try:
                    self._temporal.observe(
                        track_id=face.track_id,
                        face=face,
                        frame=frame,
                        quality=quality,
                        passive_pad_result=liveness_result,
                    )
                    t_obs = self._temporal.evaluate(
                        track_id=face.track_id,
                        frame_id=frame.frame_id,
                        timestamp=frame.timestamp,
                    )
                    if t_obs is not None:
                        result.temporal_observations.append(t_obs)
                except Exception as exc:
                    logger.warning("Temporal liveness evaluation failed: %s", exc)

            # Phase 7: Face Recognition
            recognition_result: Optional[RecognitionResult] = None
            try:
                with self._metrics.measure("recognition"):
                    import inspect
                    sig = inspect.signature(self._recognition.recognize)
                    kwargs = {}
                    if "liveness" in sig.parameters:
                        kwargs["liveness"] = liveness_result
                    if "temporal_obs" in sig.parameters:
                        kwargs["temporal_obs"] = t_obs
                    recognition_result = self._recognition.recognize(
                        face, frame, quality, **kwargs
                    )
                if recognition_result is not None:
                    result.recognition_results.append(recognition_result)
            except Exception as exc:
                logger.warning("Recognition failed: %s", exc)

            if not quality.is_usable:
                continue

            # --- Step 5: Evidence Fusion ---
            if face.track_id is not None:
                # Find the track for this face
                track = next(
                    (t for t in result.tracks if t.track_id == face.track_id),
                    None,
                )
                if track:
                    try:
                        import inspect
                        ee_sig = inspect.signature(self._evidence_engine.evaluate)
                        ee_kwargs = {}
                        if "temporal" in ee_sig.parameters:
                            ee_kwargs["temporal"] = t_obs
                        if "frame" in ee_sig.parameters:
                            ee_kwargs["frame"] = frame
                        evidence = self._evidence_engine.evaluate(
                            track=track,
                            recognition=recognition_result,
                            liveness=liveness_result,
                            quality=quality,
                            **ee_kwargs,
                        )
                        result.evidences.append(evidence)

                        # --- Step 6: Attendance Decision ---
                        event = self._attendance_engine.process_evidence(evidence)
                        if event is not None:
                            result.attendance_events.append(event)
                    except Exception as exc:
                        logger.warning("Evidence/attendance failed: %s", exc)

        # --- Step 6.1: Attendance Lifecycle Tick ---
        if hasattr(self._attendance_engine, "tick"):
            try:
                tick_events = self._attendance_engine.tick(timestamp=frame.timestamp if frame else None)
                if tick_events:
                    result.attendance_events.extend(tick_events)
            except Exception as exc:
                logger.warning("Attendance engine tick failed: %s", exc)

        # --- Step 6.5: Per-Detection Security Status Evaluation ---
        # Evaluates fail-closed security status for EVERY tracked person & standalone face independently.
        # Strict Invariants: DETECTED != LIVE, TRACKED != LIVE, LIVE != ATTENDANCE
        evaluated_tids: set[TrackId] = set()

        for track in result.tracks:
            tid = getattr(track, "track_id", None)
            if tid is not None:
                evaluated_tids.add(tid)
            # Find the face associated with this track (by track_id, not list index)
            face_obs = next(
                (f for f in result.faces if f.track_id == tid),
                None,
            )
            # Look up quality by track_id (not list index) to avoid cross-contamination
            # when quality analysis raises an exception for one of multiple faces
            face_q = quality_by_tid.get(tid) if tid is not None else None
            liv_res = next(
                (l for l in result.liveness_results if l.track_id == tid),
                None,
            )
            t_obs = next(
                (t for t in result.temporal_observations if t.track_id == tid),
                None,
            )
            sec_status = self._compute_security_status(
                frame, tid if tid is not None else TrackId(-1), face_obs, face_q, liv_res, t_obs, person_detected=True
            )
            result.security_statuses.append(sec_status)
            self._record_security_metrics(sec_status)

        for face in result.faces:
            fid = face.track_id
            if fid is not None and fid in evaluated_tids:
                continue
            if fid is not None:
                evaluated_tids.add(fid)

            # Look up quality by track_id (not list index) — index-based lookup is
            # fragile when multiple faces are present and one quality analysis failed.
            face_q = quality_by_tid.get(fid) if fid is not None else None
            liv_res = next(
                (l for l in result.liveness_results if l.track_id == fid),
                None,
            )
            # Removed: unsafe index-based fallback `liveness_results[idx]`.
            # When track_id lookup fails, None is the correct fail-closed value
            # (results in PAD_PENDING, not a cross-contaminated wrong liveness state).
            t_obs = next(
                (t for t in result.temporal_observations if t.track_id == fid),
                None,
            )
            sec_status = self._compute_security_status(
                frame, fid if fid is not None else TrackId(-1), face, face_q, liv_res, t_obs, person_detected=False
            )
            result.security_statuses.append(sec_status)
            self._record_security_metrics(sec_status)

        # --- Step 7: Visualization ---
        if self._visualization:
            try:
                self._visualization.render(
                    frame=frame,
                    tracks=result.tracks,
                    faces=result.faces,
                    metrics=self._metrics.snapshot(),
                )
            except Exception as exc:
                logger.warning("Visualization failed: %s", exc)

        return result

    def run_cycle(self) -> Optional[PipelineResult]:
        """Run a single capture-process cycle (pull frame from camera).

        Returns:
            PipelineResult if frame was captured, None if frame was dropped/empty.

        Raises:
            PipelineNotInitializedError: If pipeline is not initialized.
        """
        if not self._initialized:
            raise PipelineNotInitializedError(
                "Pipeline.run_cycle() called before initialize()"
            )

        frame = self._camera.read_frame()
        if frame is None:
            self._metrics.increment("frames_dropped")
            return None

        self._metrics.tick("capture")
        return self.process_frame(frame)

    def shutdown(self) -> None:
        """Shut down all providers gracefully."""
        logger.info("Pipeline shutting down...")
        components = [
            ("attendance", self._attendance_engine),
            ("recognition", self._recognition),
            ("liveness", self._liveness),
            ("face_detector", self._face_detector),
            ("tracker", self._tracker),
            ("detector", self._detector),
            ("camera", self._camera),
        ]
        if self._temporal is not None:
            components.append(("temporal", self._temporal))
        if self._visualization:
            components.append(("visualization", self._visualization))

        for name, component in components:
            try:
                component.shutdown()
                logger.debug("Shut down: %s", name)
            except Exception as exc:
                logger.error("Error shutting down %s: %s", name, exc)

        self._face_track_cache.clear()
        self._initialized = False
        logger.info("Pipeline shutdown complete")

    def _compute_security_status(
        self,
        frame: Frame,
        tid: TrackId,
        face_obs: Optional[FaceDetection],
        face_q: Optional[Any],
        liv_res: Optional[LivenessResult],
        t_obs: Optional[TemporalLivenessObservation],
        person_detected: bool = True,
    ) -> DetectionSecurityStatus:
        """Compute fail-closed security status for a person track or standalone face."""
        if face_obs is None:
            return DetectionSecurityStatus(
                source_id=frame.source_id,
                track_id=tid if tid is not None else TrackId(-1),
                frame_id=frame.frame_id,
                timestamp=frame.timestamp,
                person_detected=person_detected,
                face_detected=False,
                security_state=DetectionSecurityState.NO_FACE,
                reason="No face detected in person track" if person_detected else "No face detected",
            )
        elif face_q is not None and not face_q.is_usable:
            reason = "Face quality insufficient for PAD"
            if hasattr(face_q, "flags") and face_q.flags:
                reason = face_q.flags[0].replace("_", " ").title()
            return DetectionSecurityStatus(
                source_id=frame.source_id,
                track_id=tid if tid is not None else TrackId(-1),
                frame_id=frame.frame_id,
                timestamp=frame.timestamp,
                person_detected=person_detected,
                face_detected=True,
                face_quality_status=face_q.level.value if hasattr(face_q, "level") else "unusable",
                pad_status=PadDecision.INSUFFICIENT_QUALITY,
                live_score=0.0,
                spoof_score=0.0,
                uncertainty_score=1.0,
                security_state=DetectionSecurityState.QUALITY_INSUFFICIENT,
                reason=reason,
            )
        elif liv_res is None:
            return DetectionSecurityStatus(
                source_id=frame.source_id,
                track_id=tid if tid is not None else TrackId(-1),
                frame_id=frame.frame_id,
                timestamp=frame.timestamp,
                person_detected=person_detected,
                face_detected=True,
                face_quality_status=face_q.level.value if face_q and hasattr(face_q, "level") else None,
                security_state=DetectionSecurityState.PAD_PENDING,
                reason="PAD evaluation pending",
            )
        else:
            dec = liv_res.decision
            if dec is None:
                if liv_res.state == LivenessState.LIVE:
                    dec = PadDecision.BONA_FIDE
                elif liv_res.state == LivenessState.SPOOF:
                    dec = PadDecision.PRESENTATION_ATTACK
                elif liv_res.state == LivenessState.ERROR:
                    dec = PadDecision.PROCESSING_ERROR
                else:
                    dec = PadDecision.UNCERTAIN

            live_score = float(liv_res.score)
            spoof_score = round(max(0.0, min(1.0, 1.0 - live_score)), 2)
            unc_score = round(1.0 - abs(live_score - 0.5) * 2.0, 2)

            if dec == PadDecision.BONA_FIDE:
                if t_obs is not None:
                    if t_obs.state == TemporalLivenessState.PAD_CONFLICT:
                        sec_state = DetectionSecurityState.UNCERTAIN
                        reason = f"Liveness conflict under evaluation ({t_obs.reason})"
                    elif t_obs.state == TemporalLivenessState.TEMPORAL_SPOOF:
                        sec_state = DetectionSecurityState.NOT_LIVE
                        reason = f"Temporal spoof detected ({t_obs.reason})"
                    elif t_obs.state == TemporalLivenessState.TEMPORAL_LIVE:
                        sec_state = DetectionSecurityState.LIVE
                        reason = "Live face verified (passive + temporal confirmed)"
                    elif t_obs.state in (
                        TemporalLivenessState.COLLECTING,
                        TemporalLivenessState.PENDING,
                        TemporalLivenessState.EVALUATING,
                        TemporalLivenessState.INSUFFICIENT_HISTORY,
                    ):
                        sec_state = DetectionSecurityState.PAD_PENDING
                        reason = f"Temporal evidence accumulating ({t_obs.observation_count} obs)"
                    else:
                        sec_state = DetectionSecurityState.UNCERTAIN
                        reason = f"Temporal evidence uncertain ({t_obs.reason})"
                else:
                    sec_state = DetectionSecurityState.LIVE
                    reason = "Live face verified"
            elif dec == PadDecision.PRESENTATION_ATTACK:
                sec_state = DetectionSecurityState.NOT_LIVE
                reason = liv_res.reason or "Presentation attack detected"
            elif dec == PadDecision.PROCESSING_ERROR:
                sec_state = DetectionSecurityState.PAD_ERROR
                reason = liv_res.reason or "PAD processing error"
            elif dec == PadDecision.INSUFFICIENT_QUALITY:
                sec_state = DetectionSecurityState.QUALITY_INSUFFICIENT
                reason = liv_res.reason or "Quality insufficient"
            else:
                sec_state = DetectionSecurityState.UNCERTAIN
                reason = liv_res.reason or "Inconclusive liveness signals"

            return DetectionSecurityStatus(
                source_id=frame.source_id,
                track_id=tid if tid is not None else TrackId(-1),
                frame_id=frame.frame_id,
                timestamp=frame.timestamp,
                person_detected=person_detected,
                face_detected=True,
                face_quality_status=face_q.level.value if face_q and hasattr(face_q, "level") else None,
                pad_status=dec,
                live_score=live_score,
                spoof_score=spoof_score,
                uncertainty_score=unc_score,
                security_state=sec_state,
                reason=reason,
            )

    def _record_security_metrics(self, sec_status: DetectionSecurityStatus) -> None:
        """Record security state metrics."""
        self._metrics.increment("detections_total")
        if sec_status.security_state == DetectionSecurityState.LIVE:
            self._metrics.increment("detections_live")
        elif sec_status.security_state == DetectionSecurityState.NOT_LIVE:
            self._metrics.increment("detections_not_live")
        elif sec_status.security_state == DetectionSecurityState.UNCERTAIN:
            self._metrics.increment("detections_uncertain")
        elif sec_status.security_state == DetectionSecurityState.QUALITY_INSUFFICIENT:
            self._metrics.increment("detections_quality_insufficient")
        elif sec_status.security_state == DetectionSecurityState.PAD_ERROR:
            self._metrics.increment("detections_pad_error")
        elif sec_status.security_state == DetectionSecurityState.PAD_PENDING:
            self._metrics.increment("detections_pending")
        elif sec_status.security_state == DetectionSecurityState.NO_FACE:
            self._metrics.increment("detections_no_face")

        self._metrics.increment("pad_results_per_track")

    def _rollback_shutdown(self, initialized: list[str]) -> None:
        """Shut down providers that were initialized during a failed init."""
        component_map = {
            "camera": self._camera,
            "detector": self._detector,
            "tracker": self._tracker,
            "face_detector": self._face_detector,
            "liveness": self._liveness,
            "temporal": self._temporal,
            "recognition": self._recognition,
            "attendance": self._attendance_engine,
        }
        for name in reversed(initialized):
            component = component_map.get(name)
            if component:
                try:
                    component.shutdown()
                except Exception as exc:
                    logger.error("Rollback shutdown error (%s): %s", name, exc)
