"""Configuration manager — loads YAML, applies overlays, validates.

Loading priority:
1. ``configs/default.yaml`` — base defaults
2. ``configs/{environment}.yaml`` — environment-specific overlay
3. Environment variables — ``SA_CAMERA_DEVICE_ID=1`` etc. (future)
4. CLI overrides via ``--config`` (handled in main.py)
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Optional

import yaml
from pydantic import ValidationError

from app.config.schema import AppConfig
from app.core.exceptions import (
    ConfigFileNotFoundError,
    ConfigValidationError,
)

logger = logging.getLogger(__name__)

# Project root (two levels up from this file: app/config/manager.py → project root)
_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
_DEFAULT_CONFIG_DIR = _PROJECT_ROOT / "configs"


def _deep_merge(base: dict[str, Any], overlay: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge ``overlay`` into ``base``.

    - Dict values are merged recursively.
    - Non-dict values in overlay replace those in base.
    - Keys only in base are preserved.
    """
    merged = base.copy()
    for key, value in overlay.items():
        if (
            key in merged
            and isinstance(merged[key], dict)
            and isinstance(value, dict)
        ):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


class ConfigManager:
    """Loads, merges, and validates application configuration.

    Usage::

        config = ConfigManager.load()
        # or with a specific environment overlay:
        config = ConfigManager.load(environment="development")
        # or with an explicit config file:
        config = ConfigManager.load(config_path="configs/custom.yaml")
    """

    @staticmethod
    def load(
        config_path: Optional[str | Path] = None,
        environment: Optional[str] = None,
        config_dir: Optional[str | Path] = None,
    ) -> AppConfig:
        """Load and validate application configuration.

        Args:
            config_path: Explicit config file path. If provided, this is
                loaded as the sole configuration (no default/env merging).
            environment: Environment name (e.g. "development", "production").
                If provided, ``configs/{environment}.yaml`` is merged on top
                of ``configs/default.yaml``.
            config_dir: Override the configs directory path.

        Returns:
            Validated ``AppConfig`` instance.

        Raises:
            ConfigFileNotFoundError: If a required config file is missing.
            ConfigValidationError: If the config fails Pydantic validation.
        """
        configs_dir = Path(config_dir) if config_dir else _DEFAULT_CONFIG_DIR

        if config_path:
            # Explicit config — load it directly
            raw = ConfigManager._load_yaml(Path(config_path))
        else:
            # Load default config
            default_path = configs_dir / "default.yaml"
            raw = ConfigManager._load_yaml(default_path)

            # Apply environment overlay if specified
            if environment:
                env_path = configs_dir / f"{environment}.yaml"
                if env_path.exists():
                    env_raw = ConfigManager._load_yaml(env_path)
                    raw = _deep_merge(raw, env_raw)
                    logger.info(
                        "Applied environment overlay: %s",
                        env_path.name,
                    )
                else:
                    logger.warning(
                        "Environment config not found, using defaults: %s",
                        env_path,
                    )

        return ConfigManager._validate(raw)

    @staticmethod
    def _load_yaml(path: Path) -> dict[str, Any]:
        """Load a YAML file into a dict.

        Raises:
            ConfigFileNotFoundError: If the file does not exist.
        """
        if not path.exists():
            raise ConfigFileNotFoundError(f"Configuration file not found: {path}")

        logger.info("Loading configuration from: %s", path)
        with open(path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)

        if data is None:
            return {}
        if not isinstance(data, dict):
            raise ConfigValidationError(
                f"Configuration file must contain a YAML mapping, got {type(data).__name__}: {path}"
            )
        return data

    @staticmethod
    def _validate(raw: dict[str, Any]) -> AppConfig:
        """Validate raw config dict against the Pydantic schema.

        Raises:
            ConfigValidationError: With a clear error message.
        """
        try:
            config = AppConfig(**raw)
        except ValidationError as exc:
            raise ConfigValidationError(
                f"Configuration validation failed:\n{exc}"
            ) from exc

        logger.info(
            "Configuration validated: system=%s, version=%s",
            config.system.name,
            config.system.version,
        )
        return config

    @staticmethod
    def from_dict(data: dict[str, Any]) -> AppConfig:
        """Create a validated config from a plain dict (useful for testing)."""
        return ConfigManager._validate(data)
