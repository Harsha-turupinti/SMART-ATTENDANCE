"""Provider registry and factory system.

Provides a generic registry that maps provider names (from config) to
concrete implementation classes. Each subsystem has its own typed factory
function.

Usage::

    # Register a provider
    ProviderRegistry.register("detector", "yolo", YoloPersonDetector)

    # Create a provider from config
    detector = ProviderRegistry.create("detector", "yolo")

Adding a new provider requires:
1. Implement the interface (e.g., PersonDetector).
2. Register: ``ProviderRegistry.register("detector", "my_detector", MyDetector)``
3. Set config: ``detection.provider: "my_detector"``
Zero changes to the pipeline.
"""

from __future__ import annotations

import logging
from typing import Any, Type

from app.core.exceptions import ProviderNotFoundError

logger = logging.getLogger(__name__)


class ProviderRegistry:
    """Global provider registry.

    Stores a mapping of ``(category, name) → provider_class`` and creates
    instances on demand.

    Categories correspond to subsystem names:
    ``"camera"``, ``"detector"``, ``"tracker"``, ``"face_detector"``,
    ``"face_quality"``, ``"liveness"``, ``"liveness_signal"``,
    ``"recognition"``, ``"evidence"``, ``"attendance"``, ``"visualization"``.
    """

    _registry: dict[str, dict[str, Type[Any]]] = {}

    @classmethod
    def register(
        cls,
        category: str,
        name: str,
        provider_class: Type[Any],
    ) -> None:
        """Register a provider class under a category and name.

        Args:
            category: Subsystem category (e.g., "detector").
            name: Provider name (e.g., "yolo").
            provider_class: The concrete class to instantiate.
        """
        if category not in cls._registry:
            cls._registry[category] = {}

        cls._registry[category][name] = provider_class
        logger.debug(
            "Registered provider: category=%s, name=%s, class=%s",
            category,
            name,
            provider_class.__name__,
        )

    @classmethod
    def create(cls, category: str, name: str, **kwargs: Any) -> Any:
        """Create an instance of a registered provider.

        Args:
            category: Subsystem category.
            name: Provider name.
            **kwargs: Arguments passed to the provider constructor.

        Returns:
            An instance of the registered provider class.

        Raises:
            ProviderNotFoundError: If the (category, name) pair is not registered.
        """
        providers = cls._registry.get(category, {})
        provider_class = providers.get(name)

        if provider_class is None:
            available = list(providers.keys()) if providers else []
            raise ProviderNotFoundError(
                f"Provider not found: category='{category}', name='{name}'. "
                f"Available providers for '{category}': {available}"
            )

        logger.info(
            "Creating provider: category=%s, name=%s, class=%s",
            category,
            name,
            provider_class.__name__,
        )
        return provider_class(**kwargs)

    @classmethod
    def get_providers(cls, category: str) -> dict[str, Type[Any]]:
        """List all registered providers for a category.

        Returns:
            Dict mapping provider names to classes.
        """
        return dict(cls._registry.get(category, {}))

    @classmethod
    def has(cls, category: str, name: str) -> bool:
        """Check if a provider is registered."""
        return name in cls._registry.get(category, {})

    @classmethod
    def clear(cls) -> None:
        """Remove all registrations (used in testing)."""
        cls._registry.clear()

    @classmethod
    def clear_category(cls, category: str) -> None:
        """Remove all providers in a category (used in testing)."""
        cls._registry.pop(category, None)
