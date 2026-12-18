"""Integration tests for the provider factory/registry system."""

import pytest

from app.core.exceptions import ProviderNotFoundError
from app.factory.registry import ProviderRegistry
from mocks.providers import (
    MockCameraProvider,
    MockFaceDetector,
    MockPersonDetector,
    MockTracker,
)


@pytest.fixture(autouse=True)
def _clean_registry():
    """Clear the registry before and after each test."""
    ProviderRegistry.clear()
    yield
    ProviderRegistry.clear()


class TestProviderRegistration:
    def test_register_and_create(self) -> None:
        ProviderRegistry.register("detector", "mock", MockPersonDetector)
        det = ProviderRegistry.create("detector", "mock")
        assert isinstance(det, MockPersonDetector)

    def test_register_multiple_categories(self) -> None:
        ProviderRegistry.register("detector", "mock", MockPersonDetector)
        ProviderRegistry.register("tracker", "mock", MockTracker)
        assert isinstance(
            ProviderRegistry.create("detector", "mock"),
            MockPersonDetector,
        )
        assert isinstance(
            ProviderRegistry.create("tracker", "mock"),
            MockTracker,
        )

    def test_register_multiple_providers_in_category(self) -> None:
        ProviderRegistry.register("detector", "mock", MockPersonDetector)
        ProviderRegistry.register("detector", "mock_face", MockFaceDetector)
        assert ProviderRegistry.has("detector", "mock")
        assert ProviderRegistry.has("detector", "mock_face")


class TestProviderCreation:
    def test_create_with_kwargs(self) -> None:
        ProviderRegistry.register("camera", "mock", MockCameraProvider)
        cam = ProviderRegistry.create(
            "camera",
            "mock",
            resolution=(320, 240),
        )
        assert isinstance(cam, MockCameraProvider)

    def test_create_unknown_raises(self) -> None:
        with pytest.raises(ProviderNotFoundError) as exc_info:
            ProviderRegistry.create("detector", "nonexistent")
        assert "nonexistent" in str(exc_info.value)

    def test_create_unknown_category_raises(self) -> None:
        with pytest.raises(ProviderNotFoundError):
            ProviderRegistry.create("unknown_category", "mock")


class TestRegistryIntrospection:
    def test_has(self) -> None:
        assert ProviderRegistry.has("detector", "mock") is False
        ProviderRegistry.register("detector", "mock", MockPersonDetector)
        assert ProviderRegistry.has("detector", "mock") is True

    def test_get_providers(self) -> None:
        ProviderRegistry.register("detector", "a", MockPersonDetector)
        ProviderRegistry.register("detector", "b", MockFaceDetector)
        providers = ProviderRegistry.get_providers("detector")
        assert "a" in providers
        assert "b" in providers

    def test_get_providers_empty_category(self) -> None:
        providers = ProviderRegistry.get_providers("empty")
        assert providers == {}

    def test_clear_category(self) -> None:
        ProviderRegistry.register("detector", "mock", MockPersonDetector)
        ProviderRegistry.clear_category("detector")
        assert ProviderRegistry.has("detector", "mock") is False


class TestComponentReplaceability:
    """Verify that providers can be replaced — key architectural requirement."""

    def test_replace_detector(self) -> None:
        """Register a detector, then replace it with another."""
        ProviderRegistry.register("detector", "yolo", MockPersonDetector)
        det1 = ProviderRegistry.create("detector", "yolo")
        assert isinstance(det1, MockPersonDetector)

        # Replace with a different class (using FaceDetector as stand-in)
        ProviderRegistry.register("detector", "yolo", MockFaceDetector)
        det2 = ProviderRegistry.create("detector", "yolo")
        assert isinstance(det2, MockFaceDetector)
