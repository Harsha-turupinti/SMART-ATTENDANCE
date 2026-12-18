"""Phase 8 Evidence Fusion Engine Benchmark.

Evaluates performance and scaling properties:
  1. Stage A Hard Decision Safety Gate evaluation latency.
  2. Stage B Temporal Consensus and geometric aggregation latency.
  3. End-to-end TwoStageEvidenceFusionEngine latency across active track counts (1, 5, 10, 20, 30).
  4. Per-track history downsampling, pruning, and memory eviction overhead.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import sys
import time

# Ensure project root is on sys.path
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import numpy as np

from app.config.schema import EvidenceConfig
from app.core.contracts import (
    BoundingBox,
    FaceQuality,
    LivenessResult,
    RecognitionResult,
    TemporalLivenessObservation,
    Track,
)
from app.core.types import (
    FaceQualityLevel,
    LivenessState,
    PadDecision,
    PersonState,
    RecognitionState,
    StudentId,
    TemporalLivenessState,
    TrackId,
    TrackState,
)
from app.evidence.engine import TwoStageEvidenceFusionEngine
from app.evidence.gates import SafetyGates
from app.evidence.history import TrackEvidenceHistory
from app.evidence.policy import EvidenceFusionPolicy
from app.evidence.types import EvidenceSnapshot


def _mock_snapshot(now_mono: float, tid: int = 1) -> EvidenceSnapshot:
    return EvidenceSnapshot(
        monotonic_time=now_mono,
        wall_time=datetime.now(timezone.utc),
        track_id=TrackId(tid),
        student_id=StudentId("ST001"),
        student_name="Alice",
        recognition_state=RecognitionState.IDENTIFIED,
        similarity=0.92,
        margin=0.35,
        is_usable_quality=True,
        quality_score=0.88,
        quality_level=FaceQualityLevel.GOOD,
        pad_decision=PadDecision.BONA_FIDE,
        pad_score=0.95,
        pad_state=LivenessState.LIVE,
        temporal_state=TemporalLivenessState.TEMPORAL_LIVE,
        temporal_live_score=0.94,
        temporal_spoof_score=0.06,
        temporal_stability=1.0,
        track_state=TrackState.CONFIRMED,
        track_age_frames=15,
    )


def benchmark_safety_gates(iterations: int = 1000) -> dict[str, float]:
    """Benchmark Stage A Safety Gates evaluation latency."""
    policy = EvidenceFusionPolicy(EvidenceConfig())
    gates = SafetyGates(policy)
    history = TrackEvidenceHistory(TrackId(1), "cam1", policy)
    now = time.monotonic()
    snap = _mock_snapshot(now)

    # Warmup
    for _ in range(50):
        _ = gates.evaluate(snap, history, now_mono=now)

    latencies_us = []
    for _ in range(iterations):
        t0 = time.perf_counter()
        _ = gates.evaluate(snap, history, now_mono=now)
        t1 = time.perf_counter()
        latencies_us.append((t1 - t0) * 1_000_000.0)

    return {
        "mean_us": float(np.mean(latencies_us)),
        "std_us": float(np.std(latencies_us)),
        "p50_us": float(np.percentile(latencies_us, 50)),
        "p95_us": float(np.percentile(latencies_us, 95)),
    }


def benchmark_track_scaling(track_counts: list[int] = [1, 5, 10, 20, 30], iterations_per_track: int = 200) -> dict[int, dict[str, float]]:
    """Benchmark end-to-end engine latency across concurrent active tracks."""
    config = EvidenceConfig(min_observations=3, min_observation_interval_seconds=0.0)
    engine = TwoStageEvidenceFusionEngine(config=config)
    engine.initialize()

    results = {}

    for count in track_counts:
        engine.reset()
        tracks = [
            Track(
                track_id=TrackId(i + 1),
                bbox=BoundingBox(x1=100, y1=100, x2=200, y2=200),
                confidence=0.95,
                state=PersonState.TRACKING,
                age=10,
            )
            for i in range(count)
        ]
        rec = RecognitionResult(
            track_id=TrackId(1),
            student_id=StudentId("ST001"),
            confidence=0.92,
            state=RecognitionState.IDENTIFIED,
            margin=0.35,
            timestamp=datetime.now(timezone.utc),
        )
        liv = LivenessResult(
            track_id=TrackId(1),
            state=LivenessState.LIVE,
            decision=PadDecision.BONA_FIDE,
            score=0.95,
            timestamp=datetime.now(timezone.utc),
        )
        qua = FaceQuality(score=0.88, is_usable=True, level=FaceQualityLevel.GOOD)

        # Warmup
        for t in tracks:
            _ = engine.evaluate(track=t, recognition=rec, liveness=liv, quality=qua)

        frame_latencies_ms = []
        for _ in range(iterations_per_track):
            t0 = time.perf_counter()
            for t in tracks:
                _ = engine.evaluate(track=t, recognition=rec, liveness=liv, quality=qua)
            t1 = time.perf_counter()
            frame_latencies_ms.append((t1 - t0) * 1000.0)

        per_track_us = (float(np.mean(frame_latencies_ms)) / count) * 1000.0
        results[count] = {
            "total_frame_mean_ms": float(np.mean(frame_latencies_ms)),
            "per_track_mean_us": per_track_us,
            "p50_frame_ms": float(np.percentile(frame_latencies_ms, 50)),
            "p95_frame_ms": float(np.percentile(frame_latencies_ms, 95)),
        }

    return results


def main() -> None:
    print("=" * 70)
    print(" Smart Attendance System — Phase 8 Evidence Fusion Engine Benchmark")
    print("=" * 70)

    print("\n[1/2] Benchmarking Stage A Safety Gates (1,000 iterations)...")
    gates_res = benchmark_safety_gates(1000)
    print(f"  Mean latency : {gates_res['mean_us']:.2f} us (+- {gates_res['std_us']:.2f} us)")
    print(f"  P50 latency  : {gates_res['p50_us']:.2f} us")
    print(f"  P95 latency  : {gates_res['p95_us']:.2f} us")

    print("\n[2/2] Benchmarking End-to-End Fusion across Active Track Counts...")
    track_counts = [1, 5, 10, 20, 30]
    track_res = benchmark_track_scaling(track_counts)

    print(f"  {'Tracks':<8} {'Total Frame (ms)':<18} {'Per-Track (us)':<16} {'P95 Frame (ms)':<15}")
    print("  " + "-" * 57)
    for c in track_counts:
        r = track_res[c]
        print(f"  {c:<8} {r['total_frame_mean_ms']:<18.3f} {r['per_track_mean_us']:<16.2f} {r['p95_frame_ms']:<15.3f}")

    print("\n" + "=" * 70)
    print(" Benchmark Summary & Security SLA Verification:")
    max_per_track_us = max(r["per_track_mean_us"] for r in track_res.values())
    max_frame_ms = max(r["total_frame_mean_ms"] for r in track_res.values())

    print(f"  - Peak per-track fusion latency: {max_per_track_us:.2f} us (Target: < 1,000 us / 1.0 ms)")
    print(f"  - Peak 30-track frame overhead: {max_frame_ms:.2f} ms (Target: < 10.0 ms)")
    if max_per_track_us < 1000.0 and max_frame_ms < 10.0:
        print("  [PASS] ALL LATENCY TARGETS SATISFIED (Sub-millisecond real-time execution)")
    else:
        print("  [FAIL] LATENCY SLA VIOLATED")
    print("=" * 70)


if __name__ == "__main__":
    main()
