"""Unit tests for the configuration system."""

from pathlib import Path

import pytest

from app.config.manager import ConfigManager, _deep_merge
from app.config.schema import AppConfig
from app.core.exceptions import ConfigFileNotFoundError, ConfigValidationError


CONFIGS_DIR = Path(__file__).resolve().parent.parent.parent / "configs"


class TestConfigLoading:
    """Test configuration file loading."""

    def test_load_default(self) -> None:
        """Default config loads and validates successfully."""
        config = ConfigManager.load()
        assert config.system.name == "smart-attendance"
        assert config.system.version == "0.1.0"

    def test_load_with_environment(self) -> None:
        """Development overlay merges on top of defaults."""
        config = ConfigManager.load(environment="development")
        assert config.system.log_level == "DEBUG"
        # Camera resolution should be overridden
        assert config.camera.resolution == (640, 480)
        # Detection device should be overridden
        assert config.detection.device == "cpu"

    def test_default_values_preserved_after_overlay(self) -> None:
        """Fields not overridden in dev should keep default values."""
        config = ConfigManager.load(environment="development")
        # Tracking was not overridden in development.yaml
        assert config.tracking.provider == "bytetrack"
        assert config.tracking.max_age == 30

    def test_load_explicit_config(self) -> None:
        """Loading a specific config file directly."""
        config = ConfigManager.load(config_path=CONFIGS_DIR / "default.yaml")
        assert config.system.log_level == "INFO"

    def test_missing_file_raises(self) -> None:
        """Missing config file raises ConfigFileNotFoundError."""
        with pytest.raises(ConfigFileNotFoundError):
            ConfigManager.load(config_path="nonexistent.yaml")

    def test_missing_env_falls_back(self) -> None:
        """Missing environment overlay logs a warning and uses defaults."""
        config = ConfigManager.load(environment="nonexistent_env")
        assert config.system.log_level == "INFO"  # default value

    def test_from_dict(self) -> None:
        """Config can be created from a plain dict."""
        config = ConfigManager.from_dict({
            "system": {"name": "test-system"},
        })
        assert config.system.name == "test-system"
        # Other sections should use defaults
        assert config.camera.provider == "webcam"


class TestConfigValidation:
    """Test that invalid configurations fail clearly."""

    def test_invalid_log_level(self) -> None:
        """Invalid log level is rejected."""
        with pytest.raises(ConfigValidationError):
            ConfigManager.from_dict({
                "system": {"log_level": "VERBOSE"},
            })

    def test_extra_field_rejected(self) -> None:
        """Extra fields in config are rejected (extra='forbid')."""
        with pytest.raises(ConfigValidationError):
            ConfigManager.from_dict({
                "system": {"unknown_field": True},
            })

    def test_invalid_confidence_range(self) -> None:
        """Confidence thresholds must be in [0, 1]."""
        with pytest.raises(ConfigValidationError):
            ConfigManager.from_dict({
                "detection": {"confidence_threshold": 2.0},
            })

    def test_negative_fps_rejected(self) -> None:
        """FPS must be >= 1."""
        with pytest.raises(ConfigValidationError):
            ConfigManager.from_dict({
                "camera": {"fps": 0},
            })

    def test_invalid_attendance_mode(self) -> None:
        """Attendance mode must be 'quick' or 'continuous'."""
        with pytest.raises(ConfigValidationError):
            ConfigManager.from_dict({
                "attendance": {"mode": "instant"},
            })

    def test_invalid_aggregation_strategy(self) -> None:
        """Liveness aggregation strategy must be weighted|voting|threshold."""
        with pytest.raises(ConfigValidationError):
            ConfigManager.from_dict({
                "liveness": {
                    "aggregation": {"strategy": "magic"},
                },
            })


class TestDeepMerge:
    """Test the deep merge utility."""

    def test_simple_merge(self) -> None:
        base = {"a": 1, "b": 2}
        overlay = {"b": 3, "c": 4}
        result = _deep_merge(base, overlay)
        assert result == {"a": 1, "b": 3, "c": 4}

    def test_nested_merge(self) -> None:
        base = {"system": {"name": "base", "version": "1.0"}}
        overlay = {"system": {"name": "overlay"}}
        result = _deep_merge(base, overlay)
        assert result["system"]["name"] == "overlay"
        assert result["system"]["version"] == "1.0"  # preserved

    def test_base_unchanged(self) -> None:
        base = {"a": {"b": 1}}
        overlay = {"a": {"b": 2}}
        _ = _deep_merge(base, overlay)
        assert base["a"]["b"] == 1  # original not modified


class TestConfigSchema:
    """Test the Pydantic config schema directly."""

    def test_all_defaults(self) -> None:
        """AppConfig with no arguments should use all defaults."""
        config = AppConfig()
        assert config.system.name == "smart-attendance"
        assert config.camera.fps == 30
        assert config.detection.provider == "yolo"
        assert config.tracking.provider == "bytetrack"
        assert config.face.detector.provider == "scrfd"
        assert config.liveness.provider == "custom_multi_signal"
        assert config.recognition.provider == "arcface"
        assert config.attendance.mode == "quick"

    def test_liveness_subsections(self) -> None:
        """All liveness sub-configurations have defaults."""
        config = AppConfig()
        assert config.liveness.passive.enabled is True
        assert config.liveness.temporal.enabled is True
        assert config.liveness.motion.enabled is True
        assert config.liveness.texture.enabled is True
        assert config.liveness.active_challenge.enabled is False
        assert config.liveness.aggregation.strategy == "weighted"
