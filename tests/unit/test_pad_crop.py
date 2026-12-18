"""Unit tests for PAD face crop utilities (Phase 5)."""

import numpy as np
import pytest

from app.core.contracts import BoundingBox
from app.liveness.crop import extract_face_region, extract_scaled_face_crop, get_scaled_crop_bbox


class TestExtractScaledFaceCrop:
    """Tests for the 2.7× scale face crop extraction."""

    def _make_image(self, h: int = 480, w: int = 640) -> np.ndarray:
        """Create a synthetic BGR image."""
        return np.random.randint(0, 256, (h, w, 3), dtype=np.uint8)

    def _make_bbox(
        self, x1: float = 200, y1: float = 100, x2: float = 280, y2: float = 200
    ) -> BoundingBox:
        return BoundingBox(x1=x1, y1=y1, x2=x2, y2=y2)

    def test_basic_crop(self):
        """Standard face crop returns correct output size."""
        image = self._make_image()
        bbox = self._make_bbox()
        crop = extract_scaled_face_crop(image, bbox, scale=2.7, output_size=(80, 80))
        assert crop is not None
        assert crop.shape == (80, 80, 3)
        assert crop.dtype == np.uint8

    def test_scale_1_returns_face_size(self):
        """Scale 1.0 should produce a crop roughly matching the face size."""
        image = self._make_image()
        bbox = self._make_bbox()
        crop = extract_scaled_face_crop(image, bbox, scale=1.0, output_size=(64, 64))
        assert crop is not None
        assert crop.shape == (64, 64, 3)

    def test_different_output_sizes(self):
        """Crop respects the requested output_size."""
        image = self._make_image()
        bbox = self._make_bbox()
        for size in [(80, 80), (112, 112), (64, 64), (32, 32)]:
            crop = extract_scaled_face_crop(image, bbox, output_size=size)
            assert crop is not None
            assert crop.shape == (size[1], size[0], 3)

    def test_face_near_top_edge(self):
        """Face near top edge clamps correctly."""
        image = self._make_image()
        bbox = self._make_bbox(x1=200, y1=5, x2=280, y2=50)
        crop = extract_scaled_face_crop(image, bbox, scale=2.7, output_size=(80, 80))
        assert crop is not None
        assert crop.shape == (80, 80, 3)

    def test_face_near_bottom_right(self):
        """Face near bottom-right clamps correctly."""
        image = self._make_image()
        bbox = self._make_bbox(x1=580, y1=420, x2=635, y2=475)
        crop = extract_scaled_face_crop(image, bbox, scale=2.7, output_size=(80, 80))
        assert crop is not None
        assert crop.shape == (80, 80, 3)

    def test_degenerate_bbox_returns_none(self):
        """Zero-width or zero-height bbox returns None."""
        image = self._make_image()
        bbox = BoundingBox(x1=100, y1=100, x2=100, y2=100)
        crop = extract_scaled_face_crop(image, bbox)
        assert crop is None

    def test_none_image_returns_none(self):
        """None image input returns None."""
        bbox = self._make_bbox()
        crop = extract_scaled_face_crop(None, bbox)
        assert crop is None

    def test_tiny_image_returns_none(self):
        """Image smaller than minimum crop returns None."""
        image = np.zeros((2, 2, 3), dtype=np.uint8)
        bbox = self._make_bbox(x1=0, y1=0, x2=1, y2=1)
        crop = extract_scaled_face_crop(image, bbox, scale=1.0, output_size=(80, 80))
        assert crop is None


class TestExtractFaceRegion:
    """Tests for the padded face region extraction."""

    def _make_image(self, h: int = 480, w: int = 640) -> np.ndarray:
        return np.random.randint(0, 256, (h, w, 3), dtype=np.uint8)

    def _make_bbox(self) -> BoundingBox:
        return BoundingBox(x1=200, y1=100, x2=280, y2=200)

    def test_basic_extraction(self):
        """Standard extraction returns a valid crop."""
        image = self._make_image()
        bbox = self._make_bbox()
        crop = extract_face_region(image, bbox, padding=0.1)
        assert crop is not None
        assert crop.ndim == 3
        assert crop.shape[2] == 3

    def test_zero_padding(self):
        """Zero padding returns exact face region."""
        image = self._make_image()
        bbox = self._make_bbox()
        crop = extract_face_region(image, bbox, padding=0.0)
        assert crop is not None
        assert crop.shape[0] == 100  # y2 - y1
        assert crop.shape[1] == 80   # x2 - x1

    def test_none_image_returns_none(self):
        bbox = self._make_bbox()
        assert extract_face_region(None, bbox) is None

    def test_degenerate_bbox_returns_none(self):
        image = self._make_image()
        bbox = BoundingBox(x1=100, y1=100, x2=100, y2=100)
        assert extract_face_region(image, bbox) is None


class TestGetScaledCropBbox:
    """Tests for the aspect-ratio preserving crop coordinate calculator."""

    def test_center_face_expansion(self):
        """Centered face scales symmetrically."""
        bbox = BoundingBox(x1=100, y1=100, x2=200, y2=200)
        coords = get_scaled_crop_bbox((480, 640), bbox, scale=2.7)
        assert coords is not None
        x1, y1, x2, y2 = coords
        w = x2 - x1
        h = y2 - y1
        # Scale 2.7 on 100x100 -> ~270x270
        assert abs(w - 270) <= 2
        assert abs(h - 270) <= 2

    def test_boundary_shifting_top_left(self):
        """Face near (0, 0) shifts right and down without clipping."""
        bbox = BoundingBox(x1=10, y1=10, x2=90, y2=110)
        coords = get_scaled_crop_bbox((480, 640), bbox, scale=2.7)
        assert coords is not None
        x1, y1, x2, y2 = coords
        assert x1 >= 0
        assert y1 >= 0
        # Check window dimension is preserved
        expected_w = int(80 * 2.7)
        expected_h = int(100 * 2.7)
        assert abs((x2 - x1) - expected_w) <= 2
        assert abs((y2 - y1) - expected_h) <= 2

    def test_degenerate_dimensions(self):
        """Degenerate inputs return None."""
        bbox = BoundingBox(x1=50, y1=50, x2=50, y2=50)
        assert get_scaled_crop_bbox((480, 640), bbox) is None
