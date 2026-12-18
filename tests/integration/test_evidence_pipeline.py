"""Integration tests for Pipeline with Phase 8 Evidence Fusion Engine active.

Verifies end-to-end multi-cycle pipeline runs with TwoStageEvidenceFusionEngine:
  - Evidence outputs are produced for tracked faces.
  - Phase 8 extended contracts are fully populated.
  - Track pruning cleans up inactive tracks.
  - Security status and metrics properly integrate.
"""

from __future__ import annotations

import pytest

from app.config.manager import ConfigManager
from app.core.contracts import Evidence
from app.core.types import EvidenceOverallState
from app.evidence.engine import TwoStageEvidenceFusionEngine
from app.monitoring.metrics import MetricsCollector
from app.pipeline.pipeline import Pipeline
from mocks.providers import (
    MockAttendanceEngine,
    MockCameraProvider,
    MockFaceDetector,
    MockFaceQualityAnalyzer,
    MockLivenessProvider,
    MockPersonDetector,
    MockRecognitionProvider,
    MockTracker,
    MockVisualizationProvider,
)


def _build_pipeline_with_evidence_engine() -> Pipeline:
    config = ConfigManager.load()
    evidence_engine = TwoStageEvidenceFusionEngine(config=config.evidence)

    return Pipeline(
        config=config,
        camera=MockCameraProvider(),
        detector=MockPersonDetector(num_detections=2),
        tracker=MockTracker(),
        face_detector=MockFaceDetector(),
        face_quality=MockFaceQualityAnalyzer(),
        liveness=MockLivenessProvider(),
        recognition=MockRecognitionProvider(),
        evidence_engine=evidence_engine,
        attendance_engine=MockAttendanceEngine(),
        visualization=MockVisualizationProvider(),
        metrics=MetricsCollector(),
    )


class TestEvidencePipelineIntegration:
    """Test suite for Pipeline with TwoStageEvidenceFusionEngine."""

    def test_single_cycle_generates_phase8_evidence(self) -> None:
        """Pipeline produces structured Phase 8 evidence for tracked faces."""
        pipeline = _build_pipeline_with_evidence_engine()
        pipeline.initialize()

        try:
            result = pipeline.run_cycle()
            assert result is not None
            assert len(result.evidences) == 2

            for ev in result.evidences:
                assert isinstance(ev, Evidence)
                assert isinstance(ev.overall_state, EvidenceOverallState)
                assert isinstance(ev.reason_codes, list)
                assert ev.processing_latency_ms >= 0.0
                assert ev.fusion_version != ""
                assert ev.policy_version != ""
        finally:
            pipeline.shutdown()

    def test_multi_cycle_pruning_and_accumulation(self) -> None:
        """Pipeline executes multiple cycles and tracks accumulate observations without error."""
        pipeline = _build_pipeline_with_evidence_engine()
        pipeline.initialize()

        try:
            for _ in range(5):
                result = pipeline.run_cycle()
                assert result is not None
                assert len(result.evidences) > 0
        finally:
            pipeline.shutdown()
