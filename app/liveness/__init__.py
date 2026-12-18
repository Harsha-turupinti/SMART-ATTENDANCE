"""Liveness / PAD subsystem package (Phase 5).

Provides passive Presentation Attack Detection (PAD) using a dual-signal
architecture:

1. **MiniFASNet V2** (deep learning): ONNX-based single-frame PAD
   detecting print and screen replay attacks.
2. **Texture Analysis** (classical CV): LBP histogram + FFT moiré
   detection + color distribution analysis.

Both signals are aggregated by the PassivePadAggregator which implements
the existing LivenessProvider interface, plugging directly into the
pipeline without architectural changes.

Usage::

    from app.liveness import register_liveness_providers
    register_liveness_providers()

    # Or use directly:
    from app.liveness.aggregator import PassivePadAggregator
    aggregator = PassivePadAggregator(config=liveness_config)
    aggregator.initialize()
    result = aggregator.evaluate(face, frame, quality)
"""

from __future__ import annotations

import logging

logger = logging.getLogger(__name__)


def register_liveness_providers() -> None:
    """Register Phase 5 liveness providers in the factory registry.

    Registers:
    - ``passive_pad`` → PassivePadAggregator (primary Phase 5 provider)
    """
    try:
        from app.factory.registry import ProviderRegistry
        from app.liveness.aggregator import PassivePadAggregator

        ProviderRegistry.register("liveness", "passive_pad", PassivePadAggregator)
        logger.debug("Registered liveness provider: passive_pad")
    except ImportError as exc:
        logger.warning("Could not register liveness providers: %s", exc)


__all__ = [
    "register_liveness_providers",
]
