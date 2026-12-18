"""Face recognition and student identification module (Phase 7).

Provides:
- ArcFaceRecognitionProvider: Production ONNX recognition provider
- IdentityStore: In-memory/file-backed student gallery repository
- StudentEnrollment: Enrolled identity record with multi-template centroids
- Alignment utilities: 5-point facial landmark similarity transformation to 112x112
- TrackIdentityTracker: Bounded track-aware temporal consensus aggregation
- RecognitionScheduler: Intelligent inference scheduling for crowded classrooms
"""

from app.recognition.alignment import (
    ARCFACE_REFERENCE_5PTS,
    align_face_crop,
    compute_similarity_transform,
    landmarks_to_array,
    preprocess_batch_for_embedding,
    preprocess_for_embedding,
)
from app.recognition.arcface_provider import ArcFaceRecognitionProvider
from app.recognition.matching import compute_similarities, match_identity
from app.recognition.scheduler import RecognitionScheduler
from app.recognition.store import IdentityStore, StudentEnrollment, l2_normalize
from app.recognition.tracker import TrackIdentityHistory, TrackIdentityTracker
from app.recognition.visualization import RecognitionVisualizer

__all__ = [
    "ARCFACE_REFERENCE_5PTS",
    "ArcFaceRecognitionProvider",
    "IdentityStore",
    "RecognitionScheduler",
    "RecognitionVisualizer",
    "StudentEnrollment",
    "TrackIdentityHistory",
    "TrackIdentityTracker",
    "align_face_crop",
    "compute_similarities",
    "compute_similarity_transform",
    "l2_normalize",
    "landmarks_to_array",
    "match_identity",
    "preprocess_batch_for_embedding",
    "preprocess_for_embedding",
]
