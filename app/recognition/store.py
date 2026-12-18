"""Student identity store and enrollment repository.

Manages reference identities, multiple face embeddings per student, quality-weighted
centroid computation, and vectorized gallery matrices for fast identity matching.
Decoupled from persistent databases to support local, file-backed, and cloud backends.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
import logging
import os
from pathlib import Path
import threading
from typing import Any, Optional, Union

import numpy as np

from app.core.types import StudentId

logger = logging.getLogger(__name__)


def l2_normalize(embedding: np.ndarray, eps: float = 1e-10) -> np.ndarray:
    """L2-normalize a 1D or 2D embedding vector onto the unit hypersphere."""
    arr = np.asarray(embedding, dtype=np.float32)
    if arr.ndim == 1:
        norm = np.linalg.norm(arr)
        return arr / max(norm, eps)
    elif arr.ndim == 2:
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        return arr / np.maximum(norms, eps)
    else:
        raise ValueError(f"Expected 1D or 2D array, got shape {arr.shape}")


class StudentEnrollment:
    """An enrolled student identity with one or more reference embeddings.

    Attributes:
        student_id: Unique permanent student identifier.
        display_name: Human-readable student name.
        embeddings: List of (512,) L2-normalized reference embeddings.
        quality_scores: Quality assessments for each reference template.
        centroid_embedding: Quality-weighted L2-normalized consensus embedding.
        metadata: Custom metadata (e.g. roll_no, class, section, enrollment_date).
        created_at: When the student was enrolled (UTC).
    """

    def __init__(
        self,
        student_id: StudentId,
        display_name: Optional[str] = None,
        embeddings: Optional[list[np.ndarray]] = None,
        quality_scores: Optional[list[float]] = None,
        metadata: Optional[dict[str, Any]] = None,
        created_at: Optional[datetime] = None,
        name: Optional[str] = None,
        quality_weights: Optional[list[float]] = None,
    ) -> None:
        self.student_id = student_id
        self.display_name = display_name or name or str(student_id)
        self.metadata = metadata or {}
        self.created_at = created_at or datetime.now(timezone.utc)

        raw_embeddings = embeddings or []
        norm_templates: list[np.ndarray] = []
        for emb in raw_embeddings:
            norm_templates.append(self._validate_and_normalize(emb))
        self.embeddings = norm_templates

        scores = quality_scores or quality_weights
        if scores is not None and len(scores) == len(norm_templates):
            self.quality_scores = [float(q) for q in scores]
        else:
            self.quality_scores = [1.0] * len(norm_templates)

        self.centroid_embedding = self._compute_weighted_centroid()

    @property
    def name(self) -> str:
        """Alias for display_name."""
        return self.display_name

    @property
    def num_templates(self) -> int:
        """Number of reference templates."""
        return len(self.embeddings)

    def get_centroid(self) -> np.ndarray:
        """Get the consensus L2-normalized centroid embedding."""
        return self.centroid_embedding

    def _validate_and_normalize(self, emb: np.ndarray) -> np.ndarray:
        arr = np.asarray(emb, dtype=np.float32).flatten()
        if arr.shape[0] != 512:
            raise ValueError(f"Expected 512-dimensional embedding, got {arr.shape[0]}")
        if np.isnan(arr).any() or np.isinf(arr).any():
            raise ValueError("Embedding contains NaN or Inf values")
        return l2_normalize(arr)

    def _compute_weighted_centroid(self) -> np.ndarray:
        """Compute quality-weighted L2-normalized centroid embedding."""
        if not self.embeddings:
            return np.zeros(512, dtype=np.float32)
        if len(self.embeddings) == 1:
            return self.embeddings[0]

        weights = np.array([max(0.01, q) for q in self.quality_scores], dtype=np.float32)
        weights /= np.sum(weights)

        stacked = np.stack(self.embeddings, axis=0)  # (N, D)
        weighted_sum = np.sum(stacked * weights[:, np.newaxis], axis=0)
        return l2_normalize(weighted_sum)

    def add_template(
        self,
        embedding: np.ndarray,
        quality_score: Optional[float] = None,
        quality_weight: Optional[float] = None,
    ) -> None:
        """Add an additional high-quality template to the enrolled identity."""
        score = quality_score if quality_score is not None else (quality_weight if quality_weight is not None else 1.0)
        norm_emb = self._validate_and_normalize(embedding)
        self.embeddings.append(norm_emb)
        self.quality_scores.append(float(score))
        self.centroid_embedding = self._compute_weighted_centroid()

    def to_dict(self) -> dict[str, Any]:
        """Serialize enrollment record to JSON-compatible dictionary."""
        return {
            "student_id": str(self.student_id),
            "display_name": self.display_name,
            "embeddings": [emb.tolist() for emb in self.embeddings],
            "quality_scores": self.quality_scores,
            "metadata": self.metadata,
            "created_at": self.created_at.isoformat(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> StudentEnrollment:
        """Construct StudentEnrollment from serialized dictionary."""
        student_id = StudentId(data["student_id"])
        display_name = data.get("display_name", str(student_id))
        embeddings = [np.array(e, dtype=np.float32) for e in data.get("embeddings", [])]
        quality_scores = data.get("quality_scores", [])
        metadata = data.get("metadata", {})
        created_at_str = data.get("created_at")
        created_at = datetime.fromisoformat(created_at_str) if created_at_str else None

        return cls(
            student_id=student_id,
            display_name=display_name,
            embeddings=embeddings,
            quality_scores=quality_scores,
            metadata=metadata,
            created_at=created_at,
        )


class IdentityStore:
    """Thread-safe student enrollment repository with vectorized matching support.

    Provides gallery matrix acceleration for fast cosine dot products across
    all enrolled identities in a single vectorized NumPy operation.
    """

    def __init__(self, embedding_dim: int = 512) -> None:
        self.embedding_dim = embedding_dim
        self._lock = threading.RLock()
        self._students: dict[StudentId, StudentEnrollment] = {}
        # Pre-computed vectorized gallery matrices for high-throughput similarity calculation
        self._gallery_matrix: Optional[np.ndarray] = None  # (N, 512)
        self._gallery_ids: list[StudentId] = []
        self._gallery_names: list[str] = []

    def __len__(self) -> int:
        with self._lock:
            return len(self._students)

    def __contains__(self, student_id: StudentId | str) -> bool:
        with self._lock:
            return StudentId(str(student_id)) in self._students

    def enroll_student(
        self,
        student_id: StudentId | str,
        display_name: Optional[str] = None,
        embeddings: Optional[list[np.ndarray] | np.ndarray] = None,
        quality_scores: Optional[list[float]] = None,
        metadata: Optional[dict[str, Any]] = None,
        name: Optional[str] = None,
        quality_weights: Optional[list[float]] = None,
    ) -> StudentEnrollment:
        """Enroll or update a student identity."""
        sid = StudentId(str(student_id))
        d_name = display_name or name or str(student_id)
        if embeddings is None:
            emb_list: list[np.ndarray] = []
        elif isinstance(embeddings, np.ndarray) and embeddings.ndim == 1:
            emb_list = [embeddings]
        else:
            emb_list = list(embeddings)

        record = StudentEnrollment(
            student_id=sid,
            display_name=d_name,
            embeddings=emb_list,
            quality_scores=quality_scores or quality_weights,
            metadata=metadata,
        )

        with self._lock:
            self._students[sid] = record
            self._rebuild_gallery_matrix()

        logger.info("Enrolled student '%s' (%s) with %d template(s)", sid, display_name, len(emb_list))
        return record

    def remove_student(self, student_id: StudentId | str) -> bool:
        """Remove a student identity from the gallery."""
        sid = StudentId(str(student_id))
        with self._lock:
            if sid in self._students:
                del self._students[sid]
                self._rebuild_gallery_matrix()
                logger.info("Removed student '%s' from gallery", sid)
                return True
        return False

    def get_student(self, student_id: StudentId | str) -> Optional[StudentEnrollment]:
        """Look up enrolled student record by ID."""
        sid = StudentId(str(student_id))
        with self._lock:
            return self._students.get(sid)

    def list_students(self) -> list[StudentEnrollment]:
        """Return list of all enrolled students."""
        with self._lock:
            return list(self._students.values())

    @property
    def student_count(self) -> int:
        """Total number of enrolled students."""
        with self._lock:
            return len(self._students)

    def get_gallery_matrix(self) -> tuple[Optional[np.ndarray], list[StudentId], list[str]]:
        """Get the vectorized consensus gallery matrix and aligned metadata.

        Returns:
            Tuple of:
            - gallery_matrix: (N, D) array of L2-normalized centroid embeddings (or None if empty)
            - student_ids: List of N StudentId items corresponding to matrix rows
            - student_names: List of N display names
        """
        with self._lock:
            return self._gallery_matrix, list(self._gallery_ids), list(self._gallery_names)

    def _rebuild_gallery_matrix(self) -> None:
        """Rebuild the contiguous (N, D) NumPy gallery matrix for BLAS vectorization."""
        if not self._students:
            self._gallery_matrix = None
            self._gallery_ids = []
            self._gallery_names = []
            return

        ids: list[StudentId] = []
        names: list[str] = []
        centroids: list[np.ndarray] = []

        for sid, student in self._students.items():
            ids.append(sid)
            names.append(student.display_name)
            centroids.append(student.centroid_embedding)

        self._gallery_ids = ids
        self._gallery_names = names
        self._gallery_matrix = np.ascontiguousarray(np.stack(centroids, axis=0), dtype=np.float32)

    def save_to_file(self, file_path: Union[str, Path]) -> None:
        """Persist entire gallery to a JSON file."""
        path = Path(file_path)
        path.parent.mkdir(parents=True, exist_ok=True)

        with self._lock:
            payload = {
                "version": "1.0",
                "saved_at": datetime.now(timezone.utc).isoformat(),
                "students": [s.to_dict() for s in self._students.values()],
            }

        temp_path = path.with_suffix(f".tmp.{os.getpid()}")
        try:
            with open(temp_path, "w", encoding="utf-8") as f:
                json.dump(payload, f, indent=2)
            temp_path.replace(path)
        except Exception:
            if temp_path.exists():
                temp_path.unlink()
            raise

        logger.info("Saved %d enrolled identities to '%s'", len(payload["students"]), path)

    def load_from_file(self, file_path: Union[str, Path]) -> int:
        """Load gallery from JSON file. Returns count of loaded identities."""
        path = Path(file_path)
        if not path.is_file():
            logger.warning("Gallery file '%s' not found, starting with empty store", path)
            return 0

        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)

        students_data = data.get("students", [])
        count = 0
        with self._lock:
            self._students.clear()
            for s_data in students_data:
                try:
                    record = StudentEnrollment.from_dict(s_data)
                    self._students[record.student_id] = record
                    count += 1
                except Exception as exc:
                    logger.warning("Failed to deserialize student entry: %s", exc)
            self._rebuild_gallery_matrix()

        logger.info("Loaded %d enrolled identities from '%s'", count, path)
        return count

    def clear(self) -> None:
        """Clear all enrolled students."""
        with self._lock:
            self._students.clear()
            self._rebuild_gallery_matrix()
