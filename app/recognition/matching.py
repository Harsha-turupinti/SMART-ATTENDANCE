"""Identity matching and open-set decision logic.

Computes vectorized cosine similarities against the reference gallery, ranks candidate
identities, calculates Top-1 vs Top-2 separation margins, and enforces strict open-set
rules (Unknown Rejection, Ambiguity Detection for look-alikes, and Candidate Promotion).
"""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np

from app.core.contracts import RecognitionCandidate, RecognitionResult
from app.core.types import RecognitionState, StudentId, TrackId
from app.recognition.store import IdentityStore, l2_normalize

logger = logging.getLogger(__name__)


def compute_similarities(
    query_embedding: np.ndarray,
    gallery_matrix: np.ndarray,
) -> np.ndarray:
    """Compute cosine similarities between query embedding and gallery matrix.

    Both query and gallery rows must be L2-normalized.

    Args:
        query_embedding: (512,) or (1, 512) normalized vector.
        gallery_matrix: (N, 512) normalized matrix.

    Returns:
        (N,) float32 vector of cosine similarities in [-1.0, 1.0].
    """
    q = np.asarray(query_embedding, dtype=np.float32).flatten()
    if q.shape[0] != gallery_matrix.shape[1]:
        raise ValueError(
            f"Embedding dimension mismatch: query has {q.shape[0]}, gallery has {gallery_matrix.shape[1]}"
        )
    return np.dot(gallery_matrix, q)


def match_identity(
    query_embedding: np.ndarray,
    store: IdentityStore,
    similarity_threshold: float = 0.45,
    margin_threshold: float = 0.08,
    max_candidates: int = 5,
    track_id: Optional[TrackId] = None,
) -> RecognitionResult:
    """Match a normalized face embedding against the enrolled gallery.

    Enforces open-set decision policies:
    - Empty gallery -> UNKNOWN
    - Top-1 score < similarity_threshold -> UNKNOWN
    - Top-1 score >= similarity_threshold and margin < margin_threshold -> AMBIGUOUS (look-alike / twin guard)
    - Top-1 score >= similarity_threshold and margin >= margin_threshold -> CANDIDATE

    Args:
        query_embedding: (512,) float32 feature vector.
        store: IdentityStore containing enrolled reference templates.
        similarity_threshold: Acceptance threshold for positive match.
        margin_threshold: Minimum margin between Top-1 and Top-2 to rule out ambiguity.
        max_candidates: Number of top candidate matches to return.
        track_id: Originating vision track ID.

    Returns:
        Complete strongly-typed RecognitionResult.
    """
    norm_q = l2_normalize(query_embedding.flatten())
    gallery_matrix, student_ids, student_names = store.get_gallery_matrix()

    # 1. Empty gallery case
    if gallery_matrix is None or len(student_ids) == 0:
        return RecognitionResult(
            student_id=None,
            student_name=None,
            similarity=0.0,
            margin=0.0,
            confidence=0.0,
            candidates=[],
            is_recognized=False,
            state=RecognitionState.UNKNOWN,
            track_id=track_id,
            reason="Gallery is empty; no students enrolled",
            embedding=norm_q.tolist(),
        )

    # 2. Vectorized cosine similarity
    similarities = compute_similarities(norm_q, gallery_matrix)

    # 3. Sort candidates descending
    sorted_indices = np.argsort(-similarities)
    k = min(len(sorted_indices), max_candidates)

    top_candidates: list[RecognitionCandidate] = []
    for rank, idx in enumerate(sorted_indices[:k], start=1):
        sid = student_ids[idx]
        name = student_names[idx]
        sim = float(np.clip(similarities[idx], -1.0, 1.0))
        top_candidates.append(
            RecognitionCandidate(
                student_id=sid,
                student_name=name,
                similarity=round(sim, 4),
                rank=rank,
            )
        )

    top1_idx = sorted_indices[0]
    top1_id = student_ids[top1_idx]
    top1_name = student_names[top1_idx]
    top1_sim = float(np.clip(similarities[top1_idx], -1.0, 1.0))

    top2_id: Optional[StudentId] = None
    top2_sim = 0.0
    if len(sorted_indices) > 1:
        top2_idx = sorted_indices[1]
        top2_id = student_ids[top2_idx]
        top2_sim = float(np.clip(similarities[top2_idx], -1.0, 1.0))

    margin = max(0.0, top1_sim - top2_sim) if len(sorted_indices) > 1 else top1_sim

    # 4. Open-set classification rules
    if top1_sim < similarity_threshold:
        state = RecognitionState.UNKNOWN
        is_recognized = False
        res_student_id = None
        res_student_name = None
        confidence = max(0.0, 1.0 - (similarity_threshold - top1_sim))
        reason = f"Top similarity {top1_sim:.3f} below acceptance threshold {similarity_threshold:.3f}"
    elif len(sorted_indices) > 1 and margin < margin_threshold:
        state = RecognitionState.AMBIGUOUS
        is_recognized = False
        res_student_id = None
        res_student_name = None
        confidence = 0.5 * top1_sim
        reason = (
            f"Ambiguous match between {top1_name} ({top1_sim:.3f}) and {student_names[top2_idx]} "
            f"({top2_sim:.3f}): margin {margin:.3f} < threshold {margin_threshold:.3f}"
        )
    else:
        state = RecognitionState.CANDIDATE
        is_recognized = True
        res_student_id = top1_id
        res_student_name = top1_name
        # Confidence scales with similarity and margin
        margin_factor = min(1.0, margin / max(1e-5, margin_threshold))
        confidence = float(np.clip(top1_sim * (0.8 + 0.2 * margin_factor), 0.0, 1.0))
        reason = f"Candidate match for {top1_name} (similarity={top1_sim:.3f}, margin={margin:.3f})"

    return RecognitionResult(
        student_id=res_student_id,
        student_name=res_student_name,
        similarity=round(top1_sim, 4),
        margin=round(margin, 4),
        confidence=round(confidence, 4),
        candidates=top_candidates,
        is_recognized=is_recognized,
        state=state,
        second_best_student_id=top2_id,
        second_best_similarity=round(top2_sim, 4),
        attendance_eligible=False,  # Set by provider after liveness + temporal confirmation
        track_id=track_id,
        reason=reason,
        embedding=norm_q.tolist(),
    )
