"""Test facial recognition on a single image file.

Runs the complete Phase 4 (SCRFD Face Detection + Quality), Phase 5 (MiniFASNet Anti-Spoofing),
and Phase 7 (ArcFace Recognition) pipeline on a static image to verify that an enrolled
student is recognized correctly.

Usage:
    python scripts/test_recognition_on_image.py --image path/to/photo.jpg
    python scripts/test_recognition_on_image.py --image path/to/photo.jpg --show
    python scripts/test_recognition_on_image.py --image path/to/photo.jpg --output result.jpg
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path
import sys

# Ensure project root is on sys.path
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import cv2
import numpy as np

from app.config.manager import ConfigManager
from app.core.contracts import FaceDetection, Frame
from app.core.types import RecognitionState
from app.face.quality import DefaultFaceQualityAnalyzer
from app.face.scrfd_detector import ScrfdFaceDetector
from app.face.visualization import FaceVisualizer
from app.liveness.minifasnet_provider import MiniFASNetPadProvider
from app.recognition.arcface_provider import ArcFaceRecognitionProvider
from app.recognition.visualization import RecognitionVisualizer


def test_image(
    image_path: Path,
    config,
    output_path: Path | None = None,
    show_window: bool = False,
) -> None:
    if not image_path.is_file():
        print(f"[ERROR] Image file does not exist: {image_path}")
        return

    img = cv2.imread(str(image_path))
    if img is None or img.size == 0:
        print(f"[ERROR] Failed to decode image: {image_path}")
        return

    print(f"\nLoading neural models and student gallery...")
    # 1. Initialize detector
    detector = ScrfdFaceDetector(config=config.face.detector)
    detector.initialize()

    # 2. Initialize quality analyzer
    quality_analyzer = DefaultFaceQualityAnalyzer(config=config.face.quality)
    quality_analyzer.initialize()

    # 3. Initialize PAD anti-spoofing
    pad_provider = MiniFASNetPadProvider(config=config.liveness.passive)
    pad_provider.initialize()

    # 4. Initialize ArcFace recognition
    arcface = ArcFaceRecognitionProvider(config=config.recognition)
    arcface.initialize()

    gallery_count = len(arcface.store)
    print(f"Loaded {gallery_count} enrolled identity(ies) from gallery.")

    # Process frame
    frame_obj = Frame(
        image=img,
        timestamp=datetime.now(timezone.utc),
        sequence_number=1,
        source_id="test_image",
    )

    faces = detector.detect(frame_obj)
    print("\n" + "=" * 70)
    print(f"RECOGNITION TEST RESULT: {image_path.name}")
    print("=" * 70)
    print(f"Faces Detected: {len(faces)}")

    if not faces:
        print("  No face detected in the image. Ensure the face is clearly visible and well-lit.")
        print("=" * 70 + "\n")
        return

    rec_results = []
    qualities = []

    for i, face in enumerate(faces, start=1):
        quality = quality_analyzer.analyze(face, frame_obj)
        qualities.append(quality)

        pad_res = pad_provider.evaluate(face, frame_obj, quality)
        rec_res = arcface.recognize(face, frame_obj, quality, liveness=pad_res)
        rec_results.append(rec_res)

        print(f"\n--- Face #{i} ---")
        bbox = face.bbox
        print(f"  Bounding Box: [{int(bbox.x1)}, {int(bbox.y1)}, {int(bbox.x2)}, {int(bbox.y2)}]")
        print(f"  Quality: {'USABLE' if quality.is_usable else 'UNUSABLE'} (Score: {quality.score:.2f}, Yaw: {quality.yaw:+.1f}°, Pitch: {quality.pitch:+.1f}°)")

        if pad_res:
            live_status = "BONA_FIDE (LIVE)" if pad_res.is_live else f"SPOOF ({pad_res.attack_type.value if pad_res.attack_type else 'ATTACK'})"
            print(f"  Anti-Spoofing (PAD): {live_status} (Score: {pad_res.score:.2f})")

        print(f"  Recognition Result:")
        print(f"    • State: {rec_res.state.value.upper()}")
        if rec_res.student_id:
            print(f"    • Matched Student: [{rec_res.student_id}] {rec_res.student_name or ''}")
            print(f"    • Cosine Similarity: {rec_res.similarity:.4f} (Threshold: {config.recognition.similarity_threshold})")
            print(f"    • Separation Margin: {rec_res.margin:.4f}")
            print(f"    • Attendance Eligible: {rec_res.attendance_eligible}")
        else:
            print(f"    • Matched Student: None ({rec_res.reason or 'No match in gallery'})")

        if rec_res.candidates:
            print(f"    • Top Candidates:")
            for cand in rec_res.candidates[:3]:
                print(f"        Rank {cand.rank}: [{cand.student_id}] {cand.student_name} (sim: {cand.similarity:.3f})")

    print("\n" + "=" * 70)

    # Visualization
    face_viz = FaceVisualizer(draw_landmarks=True, draw_quality_badge=True, draw_pose_info=True)
    rec_viz = RecognitionVisualizer()

    annotated = face_viz.render(img, faces, qualities=qualities)
    annotated = rec_viz.render(annotated, faces, rec_results)

    save_target = output_path or image_path.parent / f"annotated_{image_path.name}"
    cv2.imwrite(str(save_target), annotated)
    print(f"Annotated result saved to: {save_target.resolve()}\n")

    if show_window:
        win_name = f"Recognition Test: {image_path.name} (Press any key to close)"
        cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(win_name, 960, 640)
        cv2.imshow(win_name, annotated)
        cv2.waitKey(0)
        cv2.destroyAllWindows()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Smart Attendance — Test Face Recognition on Image",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--image", type=str, required=True, help="Path to input image file")
    parser.add_argument("--config", type=str, default=None, help="Custom YAML config path")
    parser.add_argument("--output", type=str, default=None, help="Output image path for annotated result")
    parser.add_argument("--show", action="store_true", help="Display result in an OpenCV preview window")

    args = parser.parse_args()
    config = ConfigManager.load(config_path=args.config)
    test_image(
        image_path=Path(args.image),
        config=config,
        output_path=Path(args.output) if args.output else None,
        show_window=args.show,
    )


if __name__ == "__main__":
    main()
