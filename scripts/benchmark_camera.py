"""Camera Performance Benchmark Utility.

Measures real-time camera capture FPS, consumer read rate, frame latency/age,
dropped frame rate, interval jitter, and CPU timing.

Usage:
    python scripts/benchmark_camera.py --provider file --duration 5
    python scripts/benchmark_camera.py --provider webcam --device 0 --duration 10
    python scripts/benchmark_camera.py --provider webcam --preview
"""

from __future__ import annotations

import argparse
import statistics
import sys
import time
from pathlib import Path
from typing import Optional

# Ensure project root is in sys.path
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from app.camera.display import CameraPreviewRenderer
from app.camera.video_file import VideoFileCameraProvider, create_synthetic_video
from app.camera.webcam import WebcamCameraProvider
from app.config.schema import CameraConfig
from app.core.exceptions import CameraConnectionError
from app.core.interfaces import CameraProvider
from mocks.providers import MockCameraProvider


def run_benchmark(
    provider_type: str = "file",
    device_id: int = 0,
    source_path: str = "",
    resolution: tuple[int, int] = (640, 480),
    target_fps: int = 30,
    duration_seconds: float = 5.0,
    show_preview: bool = False,
) -> dict[str, float]:
    """Execute camera subsystem benchmark and return performance metrics.

    Args:
        provider_type: 'webcam', 'file', or 'mock'.
        device_id: Device index for webcam.
        source_path: Path to video file for file provider.
        resolution: (width, height) resolution.
        target_fps: Target acquisition FPS.
        duration_seconds: Benchmark run time.
        show_preview: Whether to render OpenCV preview window during run.

    Returns:
        Dict of measured benchmark statistics.
    """
    print("=" * 70)
    print(" SMART ATTENDANCE SYSTEM — CAMERA SUBSYSTEM BENCHMARK")
    print("=" * 70)
    print(f" Provider:         {provider_type.upper()}")
    print(f" Target FPS:       {target_fps}")
    print(f" Target Res:       {resolution[0]}x{resolution[1]}")
    print(f" Duration:         {duration_seconds:.1f} seconds")
    print(f" Preview Active:   {show_preview}")
    print("-" * 70)

    # Instantiate provider
    config = CameraConfig(
        provider=provider_type,
        device_id=device_id,
        source=source_path,
        resolution=resolution,
        fps=target_fps,
        source_id="bench_cam",
        loop=True,
    )

    camera: CameraProvider
    if provider_type == "webcam":
        try:
            camera = WebcamCameraProvider(config=config)
            camera.initialize()
        except CameraConnectionError as exc:
            print(f"[!] Webcam unavailable ({exc}). Falling back to synthetic video benchmark.")
            provider_type = "file"
            config.provider = "file"
            camera = VideoFileCameraProvider(config=config)
            camera.initialize()
    elif provider_type == "file":
        camera = VideoFileCameraProvider(config=config)
        camera.initialize()
    elif provider_type == "mock":
        camera = MockCameraProvider(resolution=resolution)
        camera.initialize()
    else:
        raise ValueError(f"Unknown provider type: {provider_type}")

    preview_renderer = CameraPreviewRenderer() if show_preview else None

    # Benchmark tracking collections
    frame_ages: list[float] = []
    frame_intervals: list[float] = []
    last_frame_id: Optional[int] = None
    last_frame_mono: Optional[float] = None
    frames_consumed: int = 0

    # CPU timing
    start_cpu = time.process_time()
    start_wall = time.perf_counter()
    end_wall = start_wall + duration_seconds

    print("Benchmarking in progress... (press Ctrl+C or 'q' to stop early)")

    try:
        while time.perf_counter() < end_wall:
            loop_now = time.perf_counter()

            frame = camera.read_frame()
            if frame is not None:
                # Track frame age (latency from capture timestamp to current time)
                age = frame.age_ms
                frame_ages.append(age)

                # Track unique frame intervals
                if last_frame_id is None or frame.sequence_number != last_frame_id:
                    frames_consumed += 1
                    if last_frame_mono is not None:
                        frame_intervals.append((loop_now - last_frame_mono) * 1000.0)
                    last_frame_mono = loop_now
                    last_frame_id = frame.sequence_number

                if preview_renderer is not None:
                    status = camera.get_status()
                    keep_going = preview_renderer.render(frame, status=status)
                    if not keep_going:
                        break

            # Simulate downstream consumer interval (e.g. 30 FPS reading rate)
            time.sleep(0.005)

    except KeyboardInterrupt:
        print("\nBenchmark stopped early by user.")
    finally:
        total_wall_time = time.perf_counter() - start_wall
        total_cpu_time = time.process_time() - start_cpu
        camera_status = camera.get_status()
        camera.shutdown()
        if preview_renderer is not None:
            preview_renderer.close()

    # Calculate statistics
    total_captured = camera_status.frames_captured
    total_dropped = camera_status.frames_dropped
    actual_capture_fps = total_captured / total_wall_time if total_wall_time > 0 else 0.0
    consumer_fps = frames_consumed / total_wall_time if total_wall_time > 0 else 0.0

    mean_age = statistics.mean(frame_ages) if frame_ages else 0.0
    p95_age = (
        sorted(frame_ages)[int(len(frame_ages) * 0.95)] if len(frame_ages) >= 20 else mean_age
    )
    max_age = max(frame_ages) if frame_ages else 0.0

    mean_interval = statistics.mean(frame_intervals) if frame_intervals else 0.0
    jitter = statistics.stdev(frame_intervals) if len(frame_intervals) >= 2 else 0.0
    cpu_percent = (total_cpu_time / total_wall_time * 100.0) if total_wall_time > 0 else 0.0

    # Print Summary Report
    print("\n" + "=" * 70)
    print(" BENCHMARK PERFORMANCE RESULTS")
    print("=" * 70)
    print(f" Elapsed Wall Time:       {total_wall_time:.2f} s")
    print(f" Process CPU Time:        {total_cpu_time:.3f} s ({cpu_percent:.1f}% CPU utilization)")
    print("-" * 70)
    print(f" Frames Captured:         {total_captured} frames")
    print(f" Frames Consumed:         {frames_consumed} frames")
    print(f" Frames Overwritten/Drop: {total_dropped} frames")
    print("-" * 70)
    print(f" Native Capture FPS:      {actual_capture_fps:.2f} FPS")
    print(f" Consumer Read FPS:       {consumer_fps:.2f} FPS")
    print("-" * 70)
    print(f" Mean Frame Age:          {mean_age:.2f} ms")
    print(f" 95th Percentile Age:     {p95_age:.2f} ms")
    print(f" Max Frame Age:           {max_age:.2f} ms")
    print(f" Mean Capture Interval:   {mean_interval:.2f} ms (Target: {1000.0 / target_fps:.2f} ms)")
    print(f" Interval Jitter (StdDev):{jitter:.2f} ms")
    print("=" * 70)

    # Health verification
    print("\nVerification Checklist:")
    passed_fps = actual_capture_fps >= (target_fps * 0.8)
    passed_latency = mean_age < 100.0  # Latency strictly low, no accumulation
    print(f" [{'PASS' if passed_fps else 'FAIL'}] Capture FPS maintained (>=80% target): {actual_capture_fps:.1f} FPS")
    print(f" [{'PASS' if passed_latency else 'FAIL'}] Low latency maintained (<100ms average): {mean_age:.1f} ms")
    print(f" [{'PASS' if total_captured > 0 else 'FAIL'}] Total captured frames > 0: {total_captured}")
    print(f" [{'PASS' if camera_status.error_message == '' else 'WARN'}] Clean health without errors: '{camera_status.error_message}'")
    print("=" * 70)

    return {
        "wall_time_seconds": total_wall_time,
        "cpu_time_seconds": total_cpu_time,
        "frames_captured": float(total_captured),
        "frames_consumed": float(frames_consumed),
        "frames_dropped": float(total_dropped),
        "capture_fps": actual_capture_fps,
        "consumer_fps": consumer_fps,
        "mean_frame_age_ms": mean_age,
        "p95_frame_age_ms": p95_age,
        "mean_interval_ms": mean_interval,
        "jitter_ms": jitter,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark Smart Attendance Camera Engine")
    parser.add_argument("--provider", type=str, default="file", choices=["webcam", "file", "mock"])
    parser.add_argument("--device", type=int, default=0, help="Webcam device index")
    parser.add_argument("--source", type=str, default="", help="Path to video file")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--duration", type=float, default=4.0, help="Duration in seconds")
    parser.add_argument("--preview", action="store_true", help="Show OpenCV preview window")
    args = parser.parse_args()

    results = run_benchmark(
        provider_type=args.provider,
        device_id=args.device,
        source_path=args.source,
        resolution=(args.width, args.height),
        target_fps=args.fps,
        duration_seconds=args.duration,
        show_preview=args.preview,
    )

    return 0 if results["frames_captured"] > 0 else 1


if __name__ == "__main__":
    sys.exit(main())
