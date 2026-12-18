"""Student enrollment utility script.

Allows enrolling students into the identity gallery for Face Recognition:
1. From one or more image files:
   python scripts/enroll_student.py --id STU001 --name "Harsh" --image path/to/photo.jpg
   python scripts/enroll_student.py --id STU001 --name "Harsh" --image-dir path/to/photos/

2. Live from webcam:
   python scripts/enroll_student.py --id STU001 --name "Harsh" --webcam

3. List enrolled students:
   python scripts/enroll_student.py --list

4. Delete a student:
   python scripts/enroll_student.py --delete STU001
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import os
from pathlib import Path
import sys
import time
from typing import Optional

import cv2
import numpy as np

# Ensure project root is in sys.path
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from app.config.manager import ConfigManager
from app.core.contracts import BoundingBox, FaceDetection, Frame
from app.core.types import StudentId
from app.face.quality import DefaultFaceQualityAnalyzer
from app.face.scrfd_detector import ScrfdFaceDetector
from app.recognition.arcface_provider import ArcFaceRecognitionProvider
from app.recognition.store import IdentityStore, StudentEnrollment


def get_gallery_path(config) -> Path:
    """Get the gallery JSON path from configuration."""
    gallery_str = getattr(config.recognition, "gallery_path", "data/identities.json")
    return Path(gallery_str)


def load_identity_store(config) -> tuple[IdentityStore, Path]:
    """Load existing identity store or create a new one."""
    gallery_path = get_gallery_path(config)
    store = IdentityStore()
    if gallery_path.is_file():
        store.load_from_file(gallery_path)
    return store, gallery_path


def list_enrolled_students(config) -> None:
    """List all currently enrolled students in the gallery."""
    store, gallery_path = load_identity_store(config)
    students = store.list_students()

    print("\n" + "=" * 65)
    print(f"ENROLLED STUDENTS GALLERY ({gallery_path})")
    print("=" * 65)

    if not students:
        print("  (Gallery is currently empty. No students enrolled yet.)")
        print("\nTo enroll a student, run:")
        print('  python scripts/enroll_student.py --id STU001 --name "Full Name" --image path/to/photo.jpg')
        print('  python scripts/enroll_student.py --id STU001 --name "Full Name" --webcam')
        print("=" * 65 + "\n")
        return

    print(f"{'Student ID':<15} | {'Display Name':<25} | {'Templates':<10} | {'Enrolled Date'}")
    print("-" * 65)
    for s in sorted(students, key=lambda x: str(x.student_id)):
        date_str = s.created_at.strftime("%Y-%m-%d %H:%M") if s.created_at else "N/A"
        print(f"{str(s.student_id):<15} | {s.display_name:<25} | {s.num_templates:<10} | {date_str}")

    print("-" * 65)
    print(f"Total enrolled students: {len(students)}")
    print("=" * 65 + "\n")


def delete_student(student_id: str, config) -> None:
    """Remove a student from the gallery."""
    store, gallery_path = load_identity_store(config)
    if store.remove_student(student_id):
        store.save_to_file(gallery_path)
        print(f"[SUCCESS] Removed student '{student_id}' from gallery.")
    else:
        print(f"[ERROR] Student '{student_id}' not found in gallery.")


def build_models(config):
    """Initialize SCRFD face detector, quality analyzer, and ArcFace provider."""
    print("Initializing face detector and ArcFace models...")
    detector = ScrfdFaceDetector(config=config.face.detector)
    detector.initialize()

    quality_analyzer = DefaultFaceQualityAnalyzer(config=config.face.quality)
    quality_analyzer.initialize()

    arcface = ArcFaceRecognitionProvider(config=config.recognition)
    arcface.initialize()

    return detector, quality_analyzer, arcface


def process_image(
    image: np.ndarray,
    detector: ScrfdFaceDetector,
    quality_analyzer: DefaultFaceQualityAnalyzer,
    arcface: ArcFaceRecognitionProvider,
) -> Optional[tuple[np.ndarray, float, FaceDetection]]:
    """Detect face, assess quality, and extract 512-D ArcFace embedding."""
    h, w = image.shape[:2]
    frame = Frame(
        image=image,
        timestamp=datetime.now(timezone.utc),
        sequence_number=1,
        source_id="enrollment",
    )

    faces = detector.detect(frame)
    if not faces:
        return None

    # Pick the largest face in frame
    face = max(faces, key=lambda f: (f.bbox.x2 - f.bbox.x1) * (f.bbox.y2 - f.bbox.y1))

    quality = quality_analyzer.analyze(face, frame)
    q_score = getattr(quality, "overall_score", None) or getattr(quality, "score", 0.8)

    # Extract 512-D ArcFace embedding using canonical landmark alignment
    embedding = arcface.extract_embedding(image, landmarks=face.landmarks, bbox=face.bbox)

    return embedding, float(q_score), face


def enroll_from_images(
    student_id: str,
    name: str,
    image_paths: list[Path],
    config,
) -> None:
    """Enroll a student from one or more image files."""
    store, gallery_path = load_identity_store(config)
    detector, quality_analyzer, arcface = build_models(config)

    embeddings: list[np.ndarray] = []
    quality_scores: list[float] = []

    print(f"\nProcessing {len(image_paths)} image(s) for Student ID '{student_id}' ({name})...")

    for p in image_paths:
        if not p.is_file():
            print(f"  [SKIP] File not found: {p}")
            continue

        img = cv2.imread(str(p))
        if img is None or img.size == 0:
            print(f"  [SKIP] Could not read image: {p}")
            continue

        result = process_image(img, detector, quality_analyzer, arcface)
        if result is None:
            print(f"  [WARN] No face detected in {p.name}. Skipping.")
            continue

        emb, q_score, face = result
        embeddings.append(emb)
        quality_scores.append(q_score)
        print(f"  [OK] Processed {p.name}: Face detected at [{int(face.bbox.x1)}, {int(face.bbox.y1)}, {int(face.bbox.x2)}, {int(face.bbox.y2)}], Quality: {q_score:.2f}")

    if not embeddings:
        print("\n[ERROR] No valid face templates could be extracted. Enrollment aborted.")
        return

    # Check if student already enrolled -> append templates
    existing = store.get_student(student_id)
    if existing is not None:
        for emb, q in zip(embeddings, quality_scores):
            existing.add_template(emb, quality_score=q)
        print(f"\n[UPDATED] Added {len(embeddings)} new template(s) to existing student '{student_id}' (Total: {existing.num_templates}).")
    else:
        store.enroll_student(
            student_id=student_id,
            display_name=name,
            embeddings=embeddings,
            quality_scores=quality_scores,
            metadata={"enrolled_from": "image_file", "source_count": len(embeddings)},
        )
        print(f"\n[SUCCESS] Enrolled student '{student_id}' ({name}) with {len(embeddings)} template(s).")

    store.save_to_file(gallery_path)
    print(f"[SAVED] Gallery saved to: {gallery_path.resolve()}")

    # Save reference photo to data/enrolled_photos/
    photo_dir = Path("data/enrolled_photos")
    photo_dir.mkdir(parents=True, exist_ok=True)
    if image_paths and image_paths[0].is_file():
        import shutil
        clean_name = "".join(c for c in name if c.isalnum() or c in (" ", "_", "-")).strip().replace(" ", "_")
        target_photo = photo_dir / f"{student_id}_{clean_name}.jpg"
        shutil.copy(str(image_paths[0]), str(target_photo))
        print(f"[SAVED] Enrolled photo saved to: {target_photo.resolve()}\n")
    else:
        print()


def enroll_from_webcam(
    student_id: str,
    name: str,
    config,
    target_samples: int = 3,
) -> None:
    """Interactive webcam enrollment mode."""
    store, gallery_path = load_identity_store(config)
    detector, quality_analyzer, arcface = build_models(config)

    device_id = getattr(config.camera, "device_id", 0)
    print(f"\nOpening webcam (device {device_id})...")
    cap = cv2.VideoCapture(device_id)
    if not cap.isOpened():
        print(f"[ERROR] Could not open webcam (device {device_id}).")
        return

    win_name = f"Enroll Student: {name} ({student_id}) — Press SPACE to Capture, ESC to Finish"
    cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win_name, 960, 640)

    captured_embeddings: list[np.ndarray] = []
    captured_qualities: list[float] = []

    print("\n" + "=" * 65)
    print(f"INTERACTIVE WEBCAM ENROLLMENT FOR: {name} (ID: {student_id})")
    print(f"Goal: Capture {target_samples} high-quality face templates.")
    print("Controls:")
    print("  [SPACE]       - Capture current face frame")
    print("  [ESC] or [Q]  - Finish enrollment and save captured templates")
    print("=" * 65 + "\n")

    frame_count = 0
    last_capture_time = 0.0

    try:
        while True:
            ret, frame_img = cap.read()
            if not ret or frame_img is None:
                time.sleep(0.01)
                continue

            frame_count += 1
            display_img = frame_img.copy()
            h, w = frame_img.shape[:2]

            # Detect faces every 2 frames for smooth UI
            frame_obj = Frame(
                image=frame_img,
                timestamp=datetime.now(timezone.utc),
                sequence_number=frame_count,
                source_id="webcam_enroll",
            )
            faces = detector.detect(frame_obj)

            best_face = None
            q_info = None
            if faces:
                best_face = max(faces, key=lambda f: (f.bbox.x2 - f.bbox.x1) * (f.bbox.y2 - f.bbox.y1))
                q_info = quality_analyzer.analyze(best_face, frame_obj)

                # Draw face box
                x1, y1 = int(best_face.bbox.x1), int(best_face.bbox.y1)
                x2, y2 = int(best_face.bbox.x2), int(best_face.bbox.y2)

                box_color = (0, 220, 100) if (q_info and q_info.is_usable) else (0, 165, 255)
                cv2.rectangle(display_img, (x1, y1), (x2, y2), box_color, 2)

                # Draw 5 landmarks
                if best_face.landmarks:
                    for lm in best_face.landmarks:
                        cv2.circle(display_img, (int(lm.x), int(lm.y)), 3, (0, 255, 255), -1)

                # Draw quality info
                status_text = f"Quality: {q_info.score:.2f} (Yaw:{q_info.yaw:+.0f}, Pitch:{q_info.pitch:+.0f})" if q_info else "Analyzing..."
                cv2.putText(display_img, status_text, (x1, max(20, y1 - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, box_color, 2)

            # Draw HUD card at top
            hud_bg = display_img[:80, :].copy()
            cv2.rectangle(display_img, (0, 0), (w, 75), (20, 24, 30), -1)
            cv2.addWeighted(hud_bg, 0.3, display_img[:80, :], 0.7, 0, display_img[:80, :])

            cv2.putText(display_img, f"STUDENT: {name} (ID: {student_id})", (15, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
            cv2.putText(display_img, f"Captured Templates: {len(captured_embeddings)} / {target_samples}", (15, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 220, 255), 2)

            hint = "Press SPACE to capture face template" if best_face else "Position face in center of camera"
            cv2.putText(display_img, hint, (w - 420, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (200, 200, 200), 1)
            cv2.putText(display_img, "Press ESC to finish & save", (w - 420, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (140, 150, 160), 1)

            cv2.imshow(win_name, display_img)
            key = cv2.waitKey(1) & 0xFF

            # ESC or 'q' to finish
            if key in (27, ord('q'), ord('Q')):
                break

            # SPACE to capture
            if key == 32:
                now_t = time.monotonic()
                if (now_t - last_capture_time) < 0.5:
                    continue  # Debounce space key

                if best_face is None or q_info is None:
                    print("[WARN] No face detected. Position yourself clearly in front of camera.")
                    continue

                if not q_info.is_usable:
                    print(f"[WARN] Face quality insufficient ({', '.join(q_info.flags)}). Look straight at camera with good lighting.")
                    continue

                emb = arcface.extract_embedding(frame_img, landmarks=best_face.landmarks, bbox=best_face.bbox)
                captured_embeddings.append(emb)
                captured_qualities.append(float(q_info.score))
                last_capture_time = now_t
                print(f"  [CAPTURED #{len(captured_embeddings)}] Template extracted with quality score {q_info.score:.2f}")

                # Flash visual feedback
                cv2.rectangle(display_img, (0, 0), (w, h), (0, 255, 0), 6)
                cv2.imshow(win_name, display_img)
                cv2.waitKey(100)

                if len(captured_embeddings) >= target_samples:
                    print(f"\n[INFO] Reached {target_samples} templates! Saving enrollment...")
                    break

    finally:
        cap.release()
        cv2.destroyAllWindows()

    if not captured_embeddings:
        print("\n[INFO] No templates captured. Enrollment cancelled.")
        return

    # Save to store
    existing = store.get_student(student_id)
    if existing is not None:
        for emb, q in zip(captured_embeddings, captured_qualities):
            existing.add_template(emb, quality_score=q)
        print(f"\n[UPDATED] Added {len(captured_embeddings)} template(s) to student '{student_id}'.")
    else:
        store.enroll_student(
            student_id=student_id,
            display_name=name,
            embeddings=captured_embeddings,
            quality_scores=captured_qualities,
            metadata={"enrolled_from": "webcam", "template_count": len(captured_embeddings)},
        )
        print(f"\n[SUCCESS] Enrolled student '{student_id}' ({name}) with {len(captured_embeddings)} template(s).")

    store.save_to_file(gallery_path)
    print(f"[SAVED] Gallery saved to: {gallery_path.resolve()}\n")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Smart Attendance System — Student Enrollment Tool",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--id", type=str, help="Student ID (e.g. STU001 or 101)")
    parser.add_argument("--name", type=str, help="Student Display Name (e.g. 'Harsh Kumar')")
    parser.add_argument("--image", type=str, help="Path to a single student face image")
    parser.add_argument("--images", nargs="+", help="Paths to multiple student face images")
    parser.add_argument("--image-dir", type=str, help="Directory containing student face photos")
    parser.add_argument("--webcam", action="store_true", help="Interactive webcam enrollment mode")
    parser.add_argument("--samples", type=int, default=3, help="Number of samples to capture in webcam mode (default: 3)")
    parser.add_argument("--list", action="store_true", help="List all enrolled students")
    parser.add_argument("--delete", type=str, help="Delete a student by ID")
    parser.add_argument("--config", type=str, default=None, help="Custom YAML config path")
    parser.add_argument("--environment", type=str, default=None, help="Environment name")

    args = parser.parse_args()

    # Load configuration
    config = ConfigManager.load(config_path=args.config, environment=args.environment)

    # 1. List
    if args.list:
        list_enrolled_students(config)
        return

    # 2. Delete
    if args.delete:
        delete_student(args.delete, config)
        return

    # 3. Validation for enrollment
    if not args.id:
        parser.error("--id is required for enrollment. (Use --list to view existing students)")

    display_name = args.name or args.id

    # 4. Webcam mode
    if args.webcam:
        enroll_from_webcam(args.id, display_name, config, target_samples=args.samples)
        return

    # 5. Image files mode
    image_paths: list[Path] = []
    if args.image:
        image_paths.append(Path(args.image))
    if args.images:
        for p in args.images:
            image_paths.append(Path(p))
    if args.image_dir:
        dir_path = Path(args.image_dir)
        if dir_path.is_dir():
            for ext in ("*.jpg", "*.jpeg", "*.png", "*.bmp", "*.webp"):
                image_paths.extend(dir_path.glob(ext))
                image_paths.extend(dir_path.glob(ext.upper()))

    if not image_paths:
        parser.error("Must specify --image, --images, --image-dir, or --webcam to enroll a student.")

    enroll_from_images(args.id, display_name, image_paths, config)


if __name__ == "__main__":
    main()
