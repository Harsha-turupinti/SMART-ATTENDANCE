"""Phase 8 Evidence Fusion Engine.

Two-stage biometric fusion architecture combining independent temporal evidence,
hard decision safety gates, and multi-modal consistency consensus.
"""

from __future__ import annotations

from app.evidence.aggregator import AggregationResult, StageBAggregator
from app.evidence.engine import TwoStageEvidenceFusionEngine
from app.evidence.gates import GateResult, SafetyGates
from app.evidence.history import EvidenceHistoryManager, TrackEvidenceHistory
from app.evidence.policy import EvidenceFusionPolicy
from app.evidence.types import (
    EvidenceOverallState,
    EvidenceReasonCode,
    EvidenceSnapshot,
    IdentityEvidenceState,
    LivenessEvidenceState,
    TrackingEvidenceState,
)
from app.evidence.visualization import EvidenceVisualizer
from app.factory.registry import ProviderRegistry

# Register Phase 8 two_stage EvidenceEngine in global ProviderRegistry
ProviderRegistry.register("evidence", "two_stage", TwoStageEvidenceFusionEngine)
ProviderRegistry.register("evidence", "production", TwoStageEvidenceFusionEngine)
ProviderRegistry.register("evidence", "phase8", TwoStageEvidenceFusionEngine)

__all__ = [
    "AggregationResult",
    "EvidenceFusionPolicy",
    "EvidenceHistoryManager",
    "EvidenceOverallState",
    "EvidenceReasonCode",
    "EvidenceSnapshot",
    "EvidenceVisualizer",
    "GateResult",
    "IdentityEvidenceState",
    "LivenessEvidenceState",
    "SafetyGates",
    "StageBAggregator",
    "TrackEvidenceHistory",
    "TrackingEvidenceState",
    "TwoStageEvidenceFusionEngine",
]
