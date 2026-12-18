"""Unit tests for Phase 7 IdentityStore and StudentEnrollment."""

from __future__ import annotations

import os
import tempfile
import numpy as np
import pytest

from app.core.types import StudentId
from app.recognition.store import IdentityStore, StudentEnrollment, l2_normalize


def _random_embedding(dim: int = 512, seed: int = 42) -> np.ndarray:
    rng = np.random.RandomState(seed)
    v = rng.randn(dim).astype(np.float32)
    return l2_normalize(v)


class TestStudentEnrollment:
    def test_enrollment_creation_and_norm(self) -> None:
        emb = _random_embedding(512, seed=1)
        enrollment = StudentEnrollment(
            student_id=StudentId("STU001"),
            name="Alice",
            embeddings=[emb],
            quality_weights=[0.9],
        )
        assert enrollment.num_templates == 1
        centroid = enrollment.get_centroid()
        assert centroid.shape == (512,)
        assert np.isclose(np.linalg.norm(centroid), 1.0, atol=1e-5)

    def test_multi_template_centroid_weighting(self) -> None:
        emb1 = _random_embedding(512, seed=10)
        emb2 = _random_embedding(512, seed=20)
        enrollment = StudentEnrollment(
            student_id=StudentId("STU002"),
            name="Bob",
            embeddings=[emb1, emb2],
            quality_weights=[0.8, 0.4],
        )
        assert enrollment.num_templates == 2
        centroid = enrollment.get_centroid()
        assert np.isclose(np.linalg.norm(centroid), 1.0, atol=1e-5)

        # Adding another template
        emb3 = _random_embedding(512, seed=30)
        enrollment.add_template(emb3, quality_weight=0.95)
        assert enrollment.num_templates == 3
        new_centroid = enrollment.get_centroid()
        assert np.isclose(np.linalg.norm(new_centroid), 1.0, atol=1e-5)

    def test_invalid_embedding_raises(self) -> None:
        enrollment = StudentEnrollment(
            student_id=StudentId("STU003"),
            name="Charlie",
        )
        # Wrong dimension
        with pytest.raises(ValueError):
            enrollment.add_template(np.zeros(256, dtype=np.float32))

        # NaN values
        nan_vec = np.zeros(512, dtype=np.float32)
        nan_vec[0] = np.nan
        with pytest.raises(ValueError):
            enrollment.add_template(nan_vec)


class TestIdentityStore:
    def test_enroll_and_retrieve(self) -> None:
        store = IdentityStore(embedding_dim=512)
        assert len(store) == 0

        emb1 = _random_embedding(512, seed=1)
        store.enroll_student(
            student_id=StudentId("STU001"),
            name="Alice",
            embeddings=[emb1],
            quality_weights=[0.9],
        )
        assert len(store) == 1
        assert "STU001" in store
        stu = store.get_student(StudentId("STU001"))
        assert stu is not None
        assert stu.name == "Alice"

    def test_gallery_matrix_construction(self) -> None:
        store = IdentityStore(embedding_dim=512)
        store.enroll_student(StudentId("S1"), "Alice", [_random_embedding(512, 1)])
        store.enroll_student(StudentId("S2"), "Bob", [_random_embedding(512, 2)])
        store.enroll_student(StudentId("S3"), "Charlie", [_random_embedding(512, 3)])

        gallery, ids, names = store.get_gallery_matrix()
        assert gallery.shape == (3, 512)
        assert ids == [StudentId("S1"), StudentId("S2"), StudentId("S3")]
        norms = np.linalg.norm(gallery, axis=1)
        assert np.allclose(norms, 1.0, atol=1e-5)

    def test_remove_student(self) -> None:
        store = IdentityStore(embedding_dim=512)
        store.enroll_student(StudentId("S1"), "Alice", [_random_embedding(512, 1)])
        assert store.remove_student(StudentId("S1")) is True
        assert len(store) == 0
        assert store.remove_student(StudentId("S1")) is False

    def test_save_and_load_file(self) -> None:
        store = IdentityStore(embedding_dim=512)
        emb1 = _random_embedding(512, 101)
        emb2 = _random_embedding(512, 102)
        store.enroll_student(
            student_id=StudentId("STU_SAVED"),
            name="Diana",
            embeddings=[emb1, emb2],
            quality_weights=[0.85, 0.90],
            metadata={"grade": "10A"},
        )

        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tf:
            temp_path = tf.name

        try:
            store.save_to_file(temp_path)

            loaded_store = IdentityStore(embedding_dim=512)
            loaded_store.load_from_file(temp_path)

            assert len(loaded_store) == 1
            assert "STU_SAVED" in loaded_store
            loaded_stu = loaded_store.get_student(StudentId("STU_SAVED"))
            assert loaded_stu is not None
            assert loaded_stu.name == "Diana"
            assert loaded_stu.num_templates == 2
            assert loaded_stu.metadata.get("grade") == "10A"
            assert np.allclose(loaded_stu.get_centroid(), store.get_student(StudentId("STU_SAVED")).get_centroid(), atol=1e-5)
        finally:
            if os.path.exists(temp_path):
                os.remove(temp_path)
