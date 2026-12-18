"""Smart Attendance System — Application Entry Point.

Loads configuration, creates providers, builds the pipeline, and runs
a mock processing cycle to validate the Phase 0 foundation.

Usage:
    python main.py
    python main.py --config configs/development.yaml
    python main.py --environment development
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import cv2

# Ensure project root is on the path
_PROJECT_ROOT = Path(__file__).resolve().parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from app.camera import (
    CameraPreviewRenderer,
    RTSPCameraProvider,
    VideoFileCameraProvider,
    WebcamCameraProvider,
    register_camera_providers,
)
from app.config.manager import ConfigManager
from app.config.schema import AppConfig
from app.core.exceptions import CameraConnectionError, SmartAttendanceError
from app.core.interfaces import AttendanceEngine, CameraProvider, EvidenceEngine, LivenessProvider, PersonDetector, Tracker
from app.factory.registry import ProviderRegistry
from app.monitoring.logger import setup_logging
from app.monitoring.metrics import MetricsCollector
from app.pipeline.pipeline import Pipeline
from mocks.providers import (
    MockAttendanceEngine,
    MockCameraProvider,
    MockEvidenceEngine,
    MockFaceDetector,
    MockFaceQualityAnalyzer,
    MockLivenessProvider,
    MockPersonDetector,
    MockRecognitionProvider,
    MockTracker,
    MockVisualizationProvider,
)

# Phase 2: import detection module to trigger provider registration
import app.detection  # noqa: F401  (side-effect: registers 'yolo' provider)

# Phase 3: import tracking module to trigger provider registration
import app.tracking  # noqa: F401  (side-effect: registers 'bytetrack', 'botsort')

# Phase 5: import liveness module to trigger provider registration
import app.liveness  # noqa: F401  (side-effect: registers 'passive_pad' provider)

logger = logging.getLogger(__name__)


def _register_providers() -> None:
    """Register all providers (real camera, real detection, real tracking, real face + mocks)."""
    # Real camera providers (Phase 1)
    register_camera_providers()
    ProviderRegistry.register("camera", "mock", MockCameraProvider)

    # Detection providers (Phase 2)
    ProviderRegistry.register("detector", "mock", MockPersonDetector)

    # Tracking providers (Phase 3)
    ProviderRegistry.register("tracker", "mock", MockTracker)

    # Face providers (Phase 4)
    from app.face.scrfd_detector import ScrfdFaceDetector
    from app.face.yunet_detector import YunetFaceDetector
    from app.face.quality import DefaultFaceQualityAnalyzer

    ProviderRegistry.register("face_detector", "scrfd", ScrfdFaceDetector)
    ProviderRegistry.register("face_detector", "yunet", YunetFaceDetector)
    ProviderRegistry.register("face_detector", "mock", MockFaceDetector)
    ProviderRegistry.register("face_quality", "default", DefaultFaceQualityAnalyzer)
    ProviderRegistry.register("face_quality", "mock", MockFaceQualityAnalyzer)

    # Mock AI providers (Phases 5-10)
    ProviderRegistry.register("liveness", "mock", MockLivenessProvider)

    # Phase 5: Passive PAD liveness provider
    from app.liveness import register_liveness_providers
    register_liveness_providers()

    ProviderRegistry.register("recognition", "mock", MockRecognitionProvider)
    from app.recognition import ArcFaceRecognitionProvider
    ProviderRegistry.register("recognition", "arcface", ArcFaceRecognitionProvider)
    ProviderRegistry.register("evidence", "mock", MockEvidenceEngine)
    from app.evidence import TwoStageEvidenceFusionEngine
    ProviderRegistry.register("attendance", "mock", MockAttendanceEngine)
    from app.attendance import ProductionAttendanceEngine
    ProviderRegistry.register("attendance", "production", ProductionAttendanceEngine)
    ProviderRegistry.register("visualization", "mock", MockVisualizationProvider)


def _build_camera_provider(config: AppConfig) -> CameraProvider:
    """Instantiate camera provider based on configuration."""
    provider_name = config.camera.provider.lower()
    from app.camera import sanitize_rtsp_url
    safe_src = sanitize_rtsp_url(config.camera.source) if config.camera.source else str(config.camera.device_id)
    logger.info("Initializing camera provider '%s' (source=%s, res=%s)", provider_name, safe_src, config.camera.resolution)

    if provider_name == "webcam":
        try:
            return WebcamCameraProvider(config=config.camera)
        except Exception as exc:
            logger.warning("Could not initialize webcam (%s). Falling back to mock camera.", exc)
            return MockCameraProvider(resolution=tuple(config.camera.resolution))
    elif provider_name in ("file", "video"):
        return VideoFileCameraProvider(config=config.camera)
    elif provider_name in ("rtsp", "ipcamera"):
        return RTSPCameraProvider(config=config.camera)
    else:
        return MockCameraProvider(resolution=tuple(config.camera.resolution))


def _build_detector(config: AppConfig) -> PersonDetector:
    """Instantiate the person detector based on configuration.

    Uses the real YoloPersonDetector when provider='yolo' (Phase 2).
    Falls back to OnnxYoloPersonDetector if torch is unavailable,
    then to MockPersonDetector as last resort.
    """
    provider_name = config.detection.provider.lower()
    if provider_name == "yolo":
        # Try PyTorch-based detector first
        try:
            from app.detection.yolo_detector import YoloPersonDetector
            # Quick check that torch can actually load
            import torch  # noqa: F401
            return YoloPersonDetector(config=config.detection)
        except (ImportError, OSError) as exc:
            logger.warning(
                "PyTorch YOLO detector unavailable (%s). Trying ONNX backend...",
                exc,
            )
            try:
                from app.detection.onnx_yolo_detector import OnnxYoloPersonDetector
                return OnnxYoloPersonDetector(config=config.detection)
            except Exception as onnx_exc:
                logger.warning(
                    "ONNX YOLO detector also failed (%s). Falling back to mock.",
                    onnx_exc,
                )
                return MockPersonDetector(num_detections=3)
    elif provider_name == "yolo_onnx":
        from app.detection.onnx_yolo_detector import OnnxYoloPersonDetector
        return OnnxYoloPersonDetector(config=config.detection)
    elif provider_name == "mock":
        return MockPersonDetector(num_detections=3)
    else:
        logger.warning(
            "Unknown detection provider '%s', falling back to mock.",
            provider_name,
        )
        return MockPersonDetector(num_detections=3)



def _build_tracker(config: AppConfig) -> Tracker:
    """Instantiate the multi-object tracker based on configuration.

    Uses ByteTrackTracker by default, BoTSortTracker as alternative,
    or falls back to MockTracker.
    """
    provider_name = config.tracking.provider.lower()
    if provider_name == "bytetrack":
        from app.tracking.bytetrack import ByteTrackTracker
        return ByteTrackTracker(config=config.tracking)
    elif provider_name == "botsort":
        from app.tracking.botsort import BoTSortTracker
        return BoTSortTracker(config=config.tracking)
    elif provider_name == "mock":
        return MockTracker()
    else:
        logger.warning(
            "Unknown tracking provider '%s', falling back to ByteTrack.",
            provider_name,
        )
        from app.tracking.bytetrack import ByteTrackTracker
        return ByteTrackTracker(config=config.tracking)


def _build_face_detector(config: AppConfig) -> FaceDetector:
    """Instantiate the face detector based on configuration.

    Uses SCRFD by default, YuNet as alternative, or MockFaceDetector.
    """
    provider_name = config.face.detector.provider.lower()
    if provider_name == "scrfd":
        from app.face.scrfd_detector import ScrfdFaceDetector
        return ScrfdFaceDetector(config=config.face.detector)
    elif provider_name == "yunet":
        from app.face.yunet_detector import YunetFaceDetector
        return YunetFaceDetector(config=config.face.detector)
    elif provider_name == "mock":
        return MockFaceDetector()
    else:
        logger.warning(
            "Unknown face detector provider '%s', falling back to SCRFD.",
            provider_name,
        )
        from app.face.scrfd_detector import ScrfdFaceDetector
        return ScrfdFaceDetector(config=config.face.detector)


def _build_face_quality_analyzer(config: AppConfig) -> FaceQualityAnalyzer:
    """Instantiate face quality analyzer based on configuration."""
    from app.face.quality import DefaultFaceQualityAnalyzer
    return DefaultFaceQualityAnalyzer(config=config.face.quality)


def _build_liveness_provider(config: AppConfig) -> LivenessProvider:
    """Instantiate the liveness provider based on configuration.

    Uses PassivePadAggregator when provider is 'passive_pad' or 'custom_multi_signal' (Phase 5).
    Falls back to MockLivenessProvider for unknown providers.
    """
    provider_name = config.liveness.provider.lower()
    if provider_name in ("passive_pad", "custom_multi_signal"):
        from app.liveness.aggregator import PassivePadAggregator
        return PassivePadAggregator(config=config.liveness)
    elif provider_name == "minifasnet":
        from app.liveness.minifasnet_provider import MiniFASNetPadProvider
        return MiniFASNetPadProvider(config=config.liveness.passive)
    elif provider_name == "texture":
        from app.liveness.texture_provider import TexturePadProvider
        return TexturePadProvider(config=config.liveness.texture)
    elif provider_name == "mock":
        return MockLivenessProvider()
    else:
        logger.info(
            "Liveness provider '%s' not yet implemented, using mock.",
            provider_name,
        )
        return MockLivenessProvider()


def _build_temporal_provider(config: AppConfig) -> Optional[TemporalLivenessProvider]:
    """Instantiate Phase 6 Temporal Liveness Provider if enabled."""
    if not config.liveness.temporal.enabled:
        return None
    from app.temporal.provider import TemporalLivenessProvider
    source_id = getattr(config.camera, "source_id", "default")
    return TemporalLivenessProvider(
        config=config.liveness.temporal,
        source_id=str(source_id),
    )


def _build_recognition_provider(config: AppConfig) -> RecognitionProvider:
    """Instantiate face recognition provider based on configuration."""
    provider_name = config.recognition.provider.lower()
    if provider_name == "arcface":
        from app.recognition import ArcFaceRecognitionProvider
        return ArcFaceRecognitionProvider(config=config.recognition)
    elif provider_name == "mock":
        return MockRecognitionProvider()
    else:
        logger.warning(
            "Unknown recognition provider '%s', attempting ArcFace then mock.",
            provider_name,
        )
        try:
            from app.recognition import ArcFaceRecognitionProvider
            return ArcFaceRecognitionProvider(config=config.recognition)
        except Exception as exc:
            logger.warning("Could not instantiate ArcFace provider (%s), falling back to mock.", exc)
            return MockRecognitionProvider()


def _build_evidence_engine(config: AppConfig) -> EvidenceEngine:
    """Instantiate evidence fusion engine based on configuration."""
    provider_name = getattr(config.evidence, "provider", "two_stage").lower() if hasattr(config, "evidence") else "two_stage"
    if provider_name in ("two_stage", "phase8", "production", "default"):
        from app.evidence import TwoStageEvidenceFusionEngine
        return TwoStageEvidenceFusionEngine(config=config.evidence)
    return MockEvidenceEngine()


def _build_attendance_engine(config: AppConfig) -> AttendanceEngine:
    """Instantiate attendance engine based on configuration."""
    provider_name = getattr(config.attendance, "provider", "production").lower() if hasattr(config, "attendance") else "production"
    if provider_name in ("production", "stateful", "phase9", "default"):
        from app.attendance import ProductionAttendanceEngine
        return ProductionAttendanceEngine(config=config.attendance)
    return MockAttendanceEngine()


def _build_pipeline(config: AppConfig, metrics: MetricsCollector) -> Pipeline:
    """Build the processing pipeline with real camera, detector, tracker, face, evidence, and attendance subsystems."""
    camera = _build_camera_provider(config)
    detector = _build_detector(config)
    tracker = _build_tracker(config)
    face_detector = _build_face_detector(config)
    face_quality = _build_face_quality_analyzer(config)
    liveness = _build_liveness_provider(config)
    temporal_provider = _build_temporal_provider(config)
    recognition = _build_recognition_provider(config)
    evidence_engine = _build_evidence_engine(config)
    attendance_engine = _build_attendance_engine(config)

    return Pipeline(
        config=config,
        camera=camera,
        detector=detector,
        tracker=tracker,
        face_detector=face_detector,
        face_quality=face_quality,
        liveness=liveness,
        recognition=recognition,
        evidence_engine=evidence_engine,
        attendance_engine=attendance_engine,
        visualization=MockVisualizationProvider(),
        metrics=metrics,
        temporal_provider=temporal_provider,
    )



def main() -> int:
    """Application entry point."""
    parser = argparse.ArgumentParser(
        description="Smart Attendance System — AI-powered classroom attendance engine",
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to a specific configuration YAML file",
    )
    parser.add_argument(
        "--environment",
        type=str,
        default=None,
        help="Environment name (e.g., development, production)",
    )
    parser.add_argument(
        "--cycles",
        type=int,
        default=5,
        help="Number of processing cycles to run (Phase 0 demo)",
    )
    parser.add_argument(
        "--preview",
        action="store_true",
        help="Run live AI pipeline preview window (Classroom Demo UI)",
    )
    parser.add_argument(
        "--debug-mode",
        action="store_true",
        help="Start preview in Debug Mode (shows raw AI metrics per track)",
    )
    parser.add_argument(
        "--preview-camera",
        action="store_true",
        help="Run raw camera-only preview window with HUD metrics overlay",
    )
    parser.add_argument(
        "--camera-provider",
        type=str,
        default=None,
        choices=["webcam", "rtsp", "ipcamera", "file", "video", "mock"],
        help="Override camera provider (webcam | rtsp | file | mock)",
    )
    parser.add_argument(
        "--camera-source",
        "--rtsp",
        type=str,
        default=None,
        dest="camera_source",
        help="Camera stream source URL, RTSP URL, device index, or file path",
    )
    args = parser.parse_args()

    # --- Load configuration ---
    try:
        config = ConfigManager.load(
            config_path=args.config,
            environment=args.environment,
        )
    except SmartAttendanceError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 1

    # --- Apply CLI Camera Overrides ---
    cam_updates: dict[str, Any] = {}
    if args.camera_provider:
        cam_updates["provider"] = args.camera_provider
    if args.camera_source:
        cam_updates["source"] = args.camera_source
        if not args.camera_provider and args.camera_source.startswith(
            ("rtsp://", "rtsps://", "http://", "https://")
        ):
            cam_updates["provider"] = "rtsp"
    if cam_updates:
        config = config.model_copy(
            update={"camera": config.camera.model_copy(update=cam_updates)}
        )

    # --- Setup logging ---
    setup_logging(
        level=config.system.log_level,
        log_format=config.system.log_format,
    )

    logger.info("=" * 60)
    logger.info(
        "Smart Attendance System v%s starting...",
        config.system.version,
    )
    logger.info("=" * 60)

    # --- Register providers ---
    _register_providers()

    # --- Optional Camera-Only Preview Mode ---
    if args.preview_camera:
        logger.info("Starting live camera-only preview mode...")
        camera = _build_camera_provider(config)
        renderer = CameraPreviewRenderer()
        try:
            camera.initialize()
            logger.info("Camera initialized. Press 'Q' or ESC in preview window to exit.")
            import time
            while True:
                frame = camera.read_frame()
                if frame is not None:
                    status = camera.get_status()
                    metrics_snapshot = camera.get_metrics() if hasattr(camera, "get_metrics") else None
                    if not renderer.render(frame, metrics=metrics_snapshot, status=status):
                        break
                time.sleep(0.005)
            logger.info("Camera preview closed cleanly.")
            return 0
        except SmartAttendanceError as exc:
            logger.error("Camera preview error: %s", exc)
            return 1
        except KeyboardInterrupt:
            logger.info("Interrupted by user")
            return 0
        finally:
            camera.shutdown()
            renderer.close()

    # --- Optional Live AI Pipeline Preview Mode (Classroom Demo UI) ---
    if args.preview:
        import time
        from app.core.contracts import Frame
        from app.core.types import CameraHealthState
        from app.visualization import ClassroomDemoRenderer, PipelineResultAdapter
        from app.visualization.types import ClassSummary

        start_mode = "DEBUG" if args.debug_mode else "DEMO"
        logger.info(
            "Starting Classroom Demo UI (mode=%s)...",
            start_mode,
        )

        metrics = MetricsCollector()
        pipeline = _build_pipeline(config, metrics)

        renderer = ClassroomDemoRenderer(mode=start_mode)
        adapter  = PipelineResultAdapter()
        window_name = "Smart Attendance — Classroom Demo"

        # One-click attendance state
        _att_active = False
        _att_start_time: float = 0.0
        _att_target_s: float = float(config.attendance.quick.observation_seconds)

        # Retrieve attendance engine reference for session queries
        _attendance_engine = getattr(pipeline, "_attendance_engine", None)

        # Camera health helper
        def _camera_live() -> bool:
            try:
                status = pipeline._camera.get_status()
                return status.health_state in (
                    CameraHealthState.STREAMING,
                    CameraHealthState.CONNECTED,
                )
            except Exception:
                return True

        try:
            logger.info("Initializing camera and neural models (YOLOv8 + SCRFD + MiniFASNet + ArcFace)...")
            pipeline.initialize()
            logger.info("=" * 60)
            logger.info(">>> CLASSROOM DEMO UI ACTIVE <<<")
            logger.info("Controls (click inside the window first):")
            logger.info("  D      — Toggle Demo / Debug mode")
            logger.info("  A      — Take Attendance (one-click)")
            logger.info("  Q / ESC — Quit")
            logger.info("=" * 60)

            while True:
                result = pipeline.run_cycle()

                if result and result.frame is not None:
                    frame_bgr = result.frame.image

                    # Build overlays from pipeline result (no AI decisions here)
                    debug_mode = renderer.mode == "DEBUG"
                    overlays, summary = adapter.build_overlays(
                        result,
                        attendance_engine=_attendance_engine,
                        debug_mode=debug_mode,
                    )

                    # One-click attendance progress
                    if _att_active:
                        elapsed = time.monotonic() - _att_start_time
                        summary.taking_attendance = True
                        summary.attendance_elapsed_s = elapsed
                        summary.attendance_target_s = _att_target_s
                        if elapsed >= _att_target_s:
                            _att_active = False
                            logger.info("One-click attendance window complete.")

                    # Render
                    annotated = renderer.render(
                        frame_bgr,
                        overlays,
                        summary=summary,
                        camera_live=_camera_live(),
                    )

                    # Show in OpenCV window
                    cv2.imshow(window_name, annotated)
                else:
                    time.sleep(0.005)

                # Key handling — 1ms wait
                key = cv2.waitKey(1) & 0xFF
                if key in (ord('q'), ord('Q'), 27):  # q / Q / ESC
                    break
                elif key in (ord('d'), ord('D')):
                    renderer.toggle_mode()
                    logger.info("Visualization mode toggled to: %s", renderer.mode)
                elif key in (ord('a'), ord('A')):
                    # Trigger one-click attendance window
                    if _attendance_engine is not None and hasattr(_attendance_engine, "start_session"):
                        try:
                            sid = _attendance_engine.start_session()
                            logger.info("One-click attendance session started: %s", sid)
                        except Exception as exc:
                            logger.warning("Could not restart attendance session: %s", exc)
                    _att_active = True
                    _att_start_time = time.monotonic()
                    logger.info("One-click attendance collection started (%gs window).", _att_target_s)

                # Check if window was closed via [X] button
                try:
                    prop = cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE)
                    if prop < 0:
                        break
                except Exception:
                    pass

            logger.info("Classroom Demo UI closed cleanly.")
            return 0

        except KeyboardInterrupt:
            logger.info("Interrupted by user")
            return 0
        except SmartAttendanceError as exc:
            logger.error("Pipeline preview error: %s", exc)
            return 1
        except Exception as exc:
            logger.exception("Unexpected error in pipeline preview: %s", exc)
            return 1
        finally:
            try:
                pipeline.shutdown()
            except Exception as exc:
                logger.debug("Error during pipeline shutdown: %s", exc)
            try:
                cv2.destroyAllWindows()
            except Exception:
                pass

    # --- Build and run pipeline ---
    metrics = MetricsCollector()
    pipeline = _build_pipeline(config, metrics)


    try:
        pipeline.initialize()
        logger.info("Running %d mock processing cycles...", args.cycles)

        for i in range(args.cycles):
            result = pipeline.run_cycle()
            if result:
                logger.info(
                    "Cycle %d: detections=%d, tracks=%d, faces=%d, "
                    "liveness=%d, events=%d",
                    i + 1,
                    len(result.detections),
                    len(result.tracks),
                    len(result.faces),
                    len(result.liveness_results),
                    len(result.attendance_events),
                )

        # Print metrics snapshot
        snapshot = metrics.snapshot()
        logger.info("--- Pipeline Metrics ---")
        logger.info("Frames processed: %d", snapshot.frames_processed)
        logger.info("Frames dropped:   %d", snapshot.frames_dropped)
        logger.info(
            "Detection latency: %.1f ms",
            snapshot.detection_latency_ms,
        )
        logger.info("Active tracks:    %d", snapshot.active_tracks)
        logger.info("--- End Metrics ---")

        logger.info("Phase 0 validation complete — all systems nominal.")
        return 0

    except SmartAttendanceError as exc:
        logger.error("Pipeline error: %s", exc)
        return 1
    except KeyboardInterrupt:
        logger.info("Interrupted by user")
        return 0
    finally:
        pipeline.shutdown()


if __name__ == "__main__":
    sys.exit(main())
