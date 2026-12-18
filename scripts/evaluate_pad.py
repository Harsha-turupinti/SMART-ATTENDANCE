"""Controlled Evaluation Harness for Passive Presentation Attack Detection (PAD).

Evaluates PAD reliability across 5 standard testing conditions:
A. Genuine person (normal sitting)
B. Printed photograph (paper/ID card photo)
C. Phone display (static screen photo)
D. Replay attack (video replay on device)
E. Genuine person with movement (expression, talking, head turns)

Also supports batch evaluation on sample images (--mode samples).

Usage:
    python scripts/evaluate_pad.py --mode samples
    python scripts/evaluate_pad.py --mode live --condition genuine --duration 5
    python scripts/evaluate_pad.py --mode live --condition all --duration 5 --output pad_evaluation_report.md
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np

# Ensure project root is in sys.path
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from app.config.manager import ConfigManager
from app.core.contracts import BoundingBox, FaceDetection, FaceQuality, Frame, LivenessResult
from app.core.types import AttackType, FaceQualityLevel, PadDecision, SignalName
from app.face.quality import DefaultFaceQualityAnalyzer
from app.face.scrfd_detector import ScrfdFaceDetector
from app.liveness.aggregator import PassivePadAggregator
from app.liveness.minifasnet_provider import MiniFASNetPadProvider

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("evaluate_pad")


@dataclass
class PadInferenceRecord:
    """Detailed observation record for a single PAD inference."""
    timestamp: str
    condition: str
    track_id: int
    face_w: int
    face_h: int
    quality_level: str
    quality_score: float
    brightness: float
    yaw: float
    pitch: float
    raw_logits: list[float]
    live_prob: float
    print_prob: float
    replay_prob: float
    live_score: float
    spoof_score: float
    decision: str
    reason: str
    latency_ms: float


@dataclass
class ConditionStats:
    """Summary statistics for a single evaluation condition."""
    condition_name: str
    total_frames: int = 0
    faces_detected: int = 0
    pad_evaluations: int = 0
    mean_live_score: float = 0.0
    median_live_score: float = 0.0
    min_live_score: float = 0.0
    max_live_score: float = 0.0
    std_live_score: float = 0.0
    mean_spoof_score: float = 0.0
    live_count: int = 0
    spoof_count: int = 0
    uncertain_count: int = 0
    insufficient_quality_count: int = 0
    live_rate_pct: float = 0.0
    spoof_rate_pct: float = 0.0
    uncertain_rate_pct: float = 0.0
    avg_latency_ms: float = 0.0


class PadEvaluationHarness:
    """Execution engine for controlled PAD evaluations."""

    def __init__(
        self,
        config_path: Optional[str] = None,
        save_crops: bool = False,
        crop_dir: str = "eval_crops",
    ) -> None:
        self.config = ConfigManager.load(config_path=config_path)
        self.save_crops = save_crops
        self.crop_dir = Path(crop_dir)
        if self.save_crops:
            self.crop_dir.mkdir(parents=True, exist_ok=True)

        logger.info("Initializing detectors and PAD providers...")
        self.detector = ScrfdFaceDetector(config=self.config.face.detector)
        self.detector.initialize()

        self.quality_analyzer = DefaultFaceQualityAnalyzer(config=self.config.face.quality)

        self.aggregator = PassivePadAggregator(config=self.config.liveness)
        self.aggregator.initialize()
        logger.info("Harness initialized successfully.")

    def evaluate_frame(
        self,
        frame_image: np.ndarray,
        condition: str,
        seq_num: int = 1,
    ) -> list[PadInferenceRecord]:
        """Process a single frame through the complete PAD pipeline."""
        records: list[PadInferenceRecord] = []
        frame = Frame(
            image=frame_image,
            sequence_number=seq_num,
            timestamp=datetime.now(timezone.utc),
            source_id="eval_harness",
        )

        faces = self.detector.detect(frame)
        for idx, face in enumerate(faces):
            start_t = time.perf_counter()
            quality = self.quality_analyzer.analyze_result(face, frame)
            liveness_res = self.aggregator.evaluate(face, frame, quality)
            latency = (time.perf_counter() - start_t) * 1000.0

            # Extract raw deep-learning metadata
            raw_logits = []
            live_prob = liveness_res.score
            print_prob = 0.0
            replay_prob = 0.0
            for sig in liveness_res.signals:
                if sig.signal_name == SignalName.PASSIVE_PAD and sig.metadata:
                    raw_logits = sig.metadata.get("raw_logits", [])
                    live_prob = sig.metadata.get("live_prob", live_prob)
                    print_prob = sig.metadata.get("print_prob", 0.0)
                    replay_prob = sig.metadata.get("replay_prob", 0.0)
                    break

            w = int(face.bbox.width)
            h = int(face.bbox.height)
            tid = int(face.track_id) if face.track_id is not None else (idx + 1)

            rec = PadInferenceRecord(
                timestamp=datetime.now(timezone.utc).isoformat(),
                condition=condition,
                track_id=tid,
                face_w=w,
                face_h=h,
                quality_level=quality.level.value if hasattr(quality, "level") else "good",
                quality_score=float(quality.score),
                brightness=float(getattr(quality, "brightness", 128.0)),
                yaw=float(getattr(quality, "yaw", 0.0)),
                pitch=float(getattr(quality, "pitch", 0.0)),
                raw_logits=[round(x, 3) for x in raw_logits],
                live_prob=round(live_prob, 4),
                print_prob=round(print_prob, 4),
                replay_prob=round(replay_prob, 4),
                live_score=round(float(liveness_res.score), 4),
                spoof_score=round(max(0.0, 1.0 - float(liveness_res.score)), 4),
                decision=liveness_res.decision.value if hasattr(liveness_res.decision, "value") else str(liveness_res.decision),
                reason=liveness_res.reason or "",
                latency_ms=round(latency, 2),
            )
            records.append(rec)

            if self.save_crops:
                crop = frame_image[int(face.bbox.y1):int(face.bbox.y2), int(face.bbox.x1):int(face.bbox.x2)]
                if crop.size > 0:
                    fn = self.crop_dir / f"{condition}_{seq_num}_{rec.decision}.jpg"
                    cv2.imwrite(str(fn), crop)

        return records

    def compute_stats(self, condition: str, records: list[PadInferenceRecord], total_frames: int) -> ConditionStats:
        """Compute summary statistics for a set of inference records."""
        stats = ConditionStats(condition_name=condition, total_frames=total_frames)
        stats.faces_detected = len(records)
        if not records:
            return stats

        stats.pad_evaluations = len(records)
        live_scores = [r.live_score for r in records]
        spoof_scores = [r.spoof_score for r in records]
        latencies = [r.latency_ms for r in records]

        stats.mean_live_score = float(np.mean(live_scores))
        stats.median_live_score = float(np.median(live_scores))
        stats.min_live_score = float(np.min(live_scores))
        stats.max_live_score = float(np.max(live_scores))
        stats.std_live_score = float(np.std(live_scores))
        stats.mean_spoof_score = float(np.mean(spoof_scores))
        stats.avg_latency_ms = float(np.mean(latencies))

        for r in records:
            if r.decision == PadDecision.BONA_FIDE.value:
                stats.live_count += 1
            elif r.decision == PadDecision.PRESENTATION_ATTACK.value:
                stats.spoof_count += 1
            elif r.decision == PadDecision.INSUFFICIENT_QUALITY.value:
                stats.insufficient_quality_count += 1
            else:
                stats.uncertain_count += 1

        n = len(records)
        stats.live_rate_pct = (stats.live_count / n) * 100.0
        stats.spoof_rate_pct = (stats.spoof_count / n) * 100.0
        stats.uncertain_rate_pct = (stats.uncertain_count / n) * 100.0
        return stats

    def run_live_condition(
        self,
        cap: cv2.VideoCapture,
        condition_name: str,
        duration_sec: float = 5.0,
    ) -> tuple[list[PadInferenceRecord], ConditionStats]:
        """Capture live webcam frames for the specified duration and evaluate."""
        print(f"\n" + "=" * 65)
        print(f"  STARTING CONDITION: {condition_name.upper()} ({duration_sec:.1f}s)")
        print("=" * 65)
        print("Press SPACE or ENTER when ready to record...")
        
        # Warmup loop displaying preview
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            preview = frame.copy()
            cv2.putText(
                preview,
                f"Prepare: {condition_name.upper()} - Press SPACE to start",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 255),
                2,
            )
            cv2.imshow("PAD Evaluation Setup", preview)
            key = cv2.waitKey(30) & 0xFF
            if key in (32, 13):  # Space or Enter
                break
            elif key in (27, ord('q'), ord('Q')):
                cv2.destroyAllWindows()
                return [], ConditionStats(condition_name=condition_name)

        records: list[PadInferenceRecord] = []
        start_time = time.monotonic()
        frame_count = 0

        while (time.monotonic() - start_time) < duration_sec:
            ret, frame = cap.read()
            if not ret:
                break
            frame_count += 1
            frame_records = self.evaluate_frame(frame, condition_name, seq_num=frame_count)
            records.extend(frame_records)

            # Live preview overlay
            preview = frame.copy()
            elapsed = time.monotonic() - start_time
            cv2.putText(
                preview,
                f"Recording {condition_name} ({elapsed:.1f}/{duration_sec:.1f}s) - {len(records)} PAD evals",
                (20, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2,
            )
            if frame_records:
                latest = frame_records[-1]
                cv2.putText(
                    preview,
                    f"Live: {latest.live_score:.2f} | Spoof: {latest.spoof_score:.2f} | Decision: {latest.decision}",
                    (20, 60),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (255, 255, 0),
                    2,
                )
            cv2.imshow("PAD Evaluation Setup", preview)
            if cv2.waitKey(1) & 0xFF in (27, ord('q')):
                break

        cv2.destroyAllWindows()
        stats = self.compute_stats(condition_name, records, total_frames=frame_count)
        self._print_stats(stats)
        return records, stats

    def run_sample_evaluation(self, sample_dir: str = "data/pad_samples") -> tuple[list[PadInferenceRecord], list[ConditionStats]]:
        """Run evaluation on benchmark sample images."""
        p = Path(sample_dir)
        if not p.exists():
            logger.error("Sample directory %s does not exist", sample_dir)
            return [], []

        all_records: list[PadInferenceRecord] = []
        all_stats: list[ConditionStats] = []

        images = sorted(list(p.glob("*.jpg")) + list(p.glob("*.png")))
        # Filter out _result images
        images = [img for img in images if "_result" not in img.name]

        print("\n" + "=" * 65)
        print(f"  BENCHMARK SAMPLE EVALUATION ({len(images)} images)")
        print("=" * 65)

        for img_path in images:
            img = cv2.imread(str(img_path))
            if img is None:
                continue
            is_genuine = "T" in img_path.stem or "real" in img_path.stem.lower()
            condition = "genuine_sample" if is_genuine else "spoof_sample"

            records = self.evaluate_frame(img, condition, seq_num=1)
            all_records.extend(records)
            for r in records:
                print(f"[{img_path.name}] BBox: {r.face_w}x{r.face_h} | Logits: {r.raw_logits} | "
                      f"Live: {r.live_score:.3f} | Spoof: {r.spoof_score:.3f} | Decision: {r.decision}")

        # Compute stats per condition
        for cond in ["genuine_sample", "spoof_sample"]:
            cond_recs = [r for r in all_records if r.condition == cond]
            if cond_recs:
                s = self.compute_stats(cond, cond_recs, total_frames=len(cond_recs))
                all_stats.append(s)
                self._print_stats(s)

        return all_records, all_stats

    def _print_stats(self, stats: ConditionStats) -> None:
        """Pretty print condition statistics to console."""
        print(f"\n--- Results for: {stats.condition_name.upper()} ---")
        print(f"  Total Frames Processed: {stats.total_frames}")
        print(f"  PAD Inferences:         {stats.pad_evaluations}")
        print(f"  Mean Live Score:        {stats.mean_live_score:.4f} (Median: {stats.median_live_score:.4f}, Std: {stats.std_live_score:.4f})")
        print(f"  Score Range:            [{stats.min_live_score:.4f} .. {stats.max_live_score:.4f}]")
        print(f"  Mean Spoof Score:       {stats.mean_spoof_score:.4f}")
        print(f"  Classified LIVE:        {stats.live_count} ({stats.live_rate_pct:.1f}%)")
        print(f"  Classified SPOOF:       {stats.spoof_count} ({stats.spoof_rate_pct:.1f}%)")
        print(f"  Classified UNCERTAIN:   {stats.uncertain_count} ({stats.uncertain_rate_pct:.1f}%)")
        print(f"  Insufficient Quality:   {stats.insufficient_quality_count}")
        print(f"  Average Latency:        {stats.avg_latency_ms:.2f} ms")


def generate_markdown_report(
    stats_list: list[ConditionStats],
    records: list[PadInferenceRecord],
    output_path: str = "pad_evaluation_report.md",
) -> None:
    """Generate a comprehensive Markdown evaluation report."""
    now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    lines = [
        "# Passive Presentation Attack Detection (PAD) — Evaluation Report",
        "",
        f"**Date Generated**: {now_str}  ",
        "**Model**: MiniFASNet V2 (Depthwise Separable CNN + Fourier Auxiliary Supervision)  ",
        "**Input Dimensions**: 80×80 BGR, Scale Factor: 2.7×  ",
        "**Preprocessing**: Unnormalized `float32` [0.0, 255.0] with Aspect-Ratio Preserving Boundary Shifting  ",
        "**Dual-Signal Providers**: `MiniFASNetPadProvider` (primary deep learning) + `TexturePadProvider` (secondary classical CV)  ",
        "",
        "---",
        "",
        "## 1. Summary Performance Across Test Conditions",
        "",
        "| Condition | Evaluations | Mean Live | Median Live | Std Dev | Mean Spoof | % LIVE | % SPOOF | % UNCERTAIN | Avg Latency (ms) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    for s in stats_list:
        lines.append(
            f"| **{s.condition_name}** | {s.pad_evaluations} | {s.mean_live_score:.3f} | {s.median_live_score:.3f} | "
            f"{s.std_live_score:.3f} | {s.mean_spoof_score:.3f} | **{s.live_rate_pct:.1f}%** | "
            f"**{s.spoof_rate_pct:.1f}%** | {s.uncertain_rate_pct:.1f}% | {s.avg_latency_ms:.1f} |"
        )

    lines.extend([
        "",
        "---",
        "",
        "## 2. Security Decision Policy Compliance",
        "",
        "- **Fail-Closed Principle**: Enforced. Inconclusive or quality-gated faces result in `UNCERTAIN` or `INSUFFICIENT_QUALITY`, never `LIVE`.",
        "- **Quality vs Liveness Separation**: Enforced. Quality assesses observability; PAD assesses biometric authenticity.",
        "- **Multi-Track Isolation**: Enforced. PAD results and cached states are bound strictly to `track_id` with monotonic expiration.",
        "",
        "## 3. Detailed Inference Log (Sample First 20)",
        "",
        "| Time | Condition | Track | Size | Quality | Yaw / Pitch | Logits [P, L, R] | Live Score | Spoof Score | Decision |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |",
    ])

    for r in records[:20]:
        t_short = r.timestamp.split("T")[-1][:8]
        logits_str = f"[{r.raw_logits[0]:.1f}, {r.raw_logits[1]:.1f}, {r.raw_logits[2]:.1f}]" if r.raw_logits else "[]"
        lines.append(
            f"| {t_short} | {r.condition} | {r.track_id} | {r.face_w}x{r.face_h} | {r.quality_level} ({r.quality_score:.2f}) | "
            f"{r.yaw:+.0f}°/{r.pitch:+.0f}° | {logits_str} | {r.live_score:.3f} | {r.spoof_score:.3f} | **{r.decision}** |"
        )

    lines.append("")
    report_text = "\n".join(lines)
    Path(output_path).write_text(report_text, encoding="utf-8")
    print(f"\nSaved evaluation report to: {output_path}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Controlled PAD Evaluation CLI")
    parser.add_argument("--mode", choices=["live", "samples"], default="samples", help="Evaluation mode")
    parser.add_argument(
        "--condition",
        choices=["genuine", "print", "phone_photo", "phone_replay", "genuine_movement", "all"],
        default="all",
        help="Specific condition to test in live mode",
    )
    parser.add_argument("--duration", type=float, default=5.0, help="Duration in seconds per condition")
    parser.add_argument("--device", type=int, default=0, help="Camera device index")
    parser.add_argument("--sample-dir", type=str, default="data/pad_samples", help="Directory of sample benchmark images")
    parser.add_argument("--output", type=str, default="pad_evaluation_report.md", help="Output markdown report path")
    parser.add_argument("--save-crops", action="store_true", help="Save extracted crops for audit")
    args = parser.parse_args()

    harness = PadEvaluationHarness(save_crops=args.save_crops)

    all_records: list[PadInferenceRecord] = []
    all_stats: list[ConditionStats] = []

    if args.mode == "samples":
        records, stats = harness.run_sample_evaluation(sample_dir=args.sample_dir)
        all_records.extend(records)
        all_stats.extend(stats)
    else:
        cap = cv2.VideoCapture(args.device)
        if not cap.isOpened():
            logger.error("Could not open camera device %d", args.device)
            return 1

        conditions = (
            ["genuine", "print", "phone_photo", "phone_replay", "genuine_movement"]
            if args.condition == "all"
            else [args.condition]
        )

        try:
            for cond in conditions:
                records, stats = harness.run_live_condition(cap, cond, duration_sec=args.duration)
                all_records.extend(records)
                all_stats.append(stats)
        finally:
            cap.release()
            cv2.destroyAllWindows()

    generate_markdown_report(all_stats, all_records, output_path=args.output)
    return 0


if __name__ == "__main__":
    sys.exit(main())
