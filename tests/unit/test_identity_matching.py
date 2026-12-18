"""Unit tests for Phase 7 biometric matching algorithms."""

from __future__ import annotations

import numpy as np
import pytest

from app.core.types import RecognitionState, StudentId
from app.recognition.matching import compute_similarities, match_identity
from app.recognition.store import IdentityStore, l2_normalize


def _norm_vector(values: list[float], dim: int = 512) -> np.ndarray:
    v = np.zeros(dim, dtype=np.float32)
    v[:len(values)] = values
    return l2_normalize(v)


class TestIdentityMatching:
    def test_empty_gallery_returns_unknown(self) -> None:
        store = IdentityStore(embedding_dim=512)
        query = _norm_vector([1.0, 0.0])
        result = match_identity(query, store, similarity_threshold=0.45)
        assert result.state == RecognitionState.UNKNOWN
        assert result.student_id is None
        assert result.similarity == 0.0
        assert result.is_recognized is False

    def test_clean_match_above_threshold(self) -> None:
        store = IdentityStore(embedding_dim=512)
        # Alice embedding along axis 0
        alice_emb = _norm_vector([1.0, 0.0, 0.0])
        store.enroll_student(StudentId("ALICE"), "Alice", [alice_emb])

        # Query very close to Alice
        query = _norm_vector([0.98, 0.05, 0.0])
        result = match_identity(
            query,
            store,
            similarity_threshold=0.45,
            margin_threshold=0.10,
        )
        assert result.state == RecognitionState.CANDIDATE  # single observation is candidate until temporal consensus
        assert result.student_id == StudentId("ALICE")
        assert result.similarity > 0.90
        assert result.margin >= 0.90
        assert len(result.candidates) == 1
        assert result.candidates[0].student_id == StudentId("ALICE")

    def test_open_set_unknown_rejection(self) -> None:
        store = IdentityStore(embedding_dim=512)
        alice_emb = _norm_vector([1.0, 0.0, 0.0])
        store.enroll_student(StudentId("ALICE"), "Alice", [alice_emb])

        # Query orthogonal to Alice (similarity ~ 0.0)
        query = _norm_vector([0.0, 1.0, 0.0])
        result = match_identity(
            query,
            store,
            similarity_threshold=0.45,
        )
        assert result.state == RecognitionState.UNKNOWN
        assert result.student_id is None
        assert result.similarity < 0.45
        assert result.is_recognized is False

    def test_ambiguous_lookalike_margin_guard(self) -> None:
        """When top-1 and top-2 are too close (delta < margin_threshold), match is AMBIGUOUS."""
        store = IdentityStore(embedding_dim=512)
        # Two very similar student templates (look-alikes / twins)
        twin1_emb = _norm_vector([0.8, 0.2, 0.0])
        twin2_emb = _norm_vector([0.79, 0.22, 0.0])
        store.enroll_student(StudentId("TWIN1"), "Twin 1", [twin1_emb])
        store.enroll_student(StudentId("TWIN2"), "Twin 2", [twin2_emb])

        # Query aligns closely with both
        query = _norm_vector([0.8, 0.21, 0.0])
        result = match_identity(
            query,
            store,
            similarity_threshold=0.45,
            margin_threshold=0.10,  # require 0.10 margin between top 1 and top 2
        )
        assert result.state == RecognitionState.AMBIGUOUS
        assert result.student_id is None
        assert result.margin < 0.10
        assert len(result.candidates) >= 2
        assert "ambiguous" in (result.reason or "").lower()

    def test_multi_candidate_ranking(self) -> None:
        store = IdentityStore(embedding_dim=512)
        store.enroll_student(StudentId("S1"), "S1", [_norm_vector([1.0, 0.0, 0.0])])
        store.enroll_student(StudentId("S2"), "S2", [_norm_vector([0.7, 0.7, 0.0])])
        store.enroll_student(StudentId("S3"), "S3", [_norm_vector([0.0, 1.0, 0.0])])

        query = _norm_vector([0.9, 0.1, 0.0])
        result = match_identity(
            query,
            store,
            similarity_threshold=0.40,
            max_candidates=2,
        )
        assert len(result.candidates) == 2
        assert result.candidates[0].student_id == StudentId("S1")
        assert result.candidates[1].student_id == StudentId("S2")
        assert result.candidates[0].similarity > result.candidates[1].similarity
