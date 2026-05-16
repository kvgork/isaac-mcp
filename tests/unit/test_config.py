"""
Unit tests for IsaacMCPSettings.from_env().

Verifies env-var reading, fallback on invalid values, and defaults.
"""

from __future__ import annotations

import os
from pathlib import Path
from unittest.mock import patch

import pytest

from isaac_mcp.config import IsaacMCPSettings


class TestFromEnvDefaults:
    def test_defaults_when_no_env_vars(self) -> None:
        env_clean = {k: v for k, v in os.environ.items() if not k.startswith("ISAAC_MCP_")}
        with patch.dict(os.environ, env_clean, clear=True):
            cfg = IsaacMCPSettings.from_env()
        assert cfg.headless_default is True
        assert cfg.physics_dt == pytest.approx(1.0 / 60.0)
        assert cfg.rendering_dt == pytest.approx(1.0 / 60.0)
        assert cfg.lock_path == Path("/tmp/isaac-mcp.lock")


class TestFromEnvReadsVars:
    def test_headless_default_false(self) -> None:
        with patch.dict(os.environ, {"ISAAC_MCP_HEADLESS_DEFAULT": "false"}):
            cfg = IsaacMCPSettings.from_env()
        assert cfg.headless_default is False

    def test_headless_default_true_with_1(self) -> None:
        with patch.dict(os.environ, {"ISAAC_MCP_HEADLESS_DEFAULT": "1"}):
            cfg = IsaacMCPSettings.from_env()
        assert cfg.headless_default is True

    def test_physics_dt_read_from_env(self) -> None:
        with patch.dict(os.environ, {"ISAAC_MCP_PHYSICS_DT": "0.01"}):
            cfg = IsaacMCPSettings.from_env()
        assert cfg.physics_dt == pytest.approx(0.01)

    def test_rendering_dt_read_from_env(self) -> None:
        with patch.dict(os.environ, {"ISAAC_MCP_RENDERING_DT": "0.02"}):
            cfg = IsaacMCPSettings.from_env()
        assert cfg.rendering_dt == pytest.approx(0.02)

    def test_lab_workspace_read_from_env(self) -> None:
        with patch.dict(os.environ, {"ISAAC_MCP_LAB_WORKSPACE": "/tmp/my-lab"}):
            cfg = IsaacMCPSettings.from_env()
        assert cfg.lab_workspace == Path("/tmp/my-lab")

    def test_train_log_root_read_from_env(self) -> None:
        with patch.dict(os.environ, {"ISAAC_MCP_TRAIN_LOG_ROOT": "/tmp/logs"}):
            cfg = IsaacMCPSettings.from_env()
        assert cfg.train_log_root == Path("/tmp/logs")

    def test_lock_path_read_from_env(self) -> None:
        with patch.dict(os.environ, {"ISAAC_MCP_LOCK_PATH": "/tmp/custom.lock"}):
            cfg = IsaacMCPSettings.from_env()
        assert cfg.lock_path == Path("/tmp/custom.lock")


class TestFromEnvFallback:
    def test_invalid_physics_dt_falls_back_to_default(self) -> None:
        """Invalid float value for ISAAC_MCP_PHYSICS_DT must not crash."""
        with patch.dict(os.environ, {"ISAAC_MCP_PHYSICS_DT": "not_a_float"}):
            cfg = IsaacMCPSettings.from_env()
        assert cfg.physics_dt == pytest.approx(1.0 / 60.0)

    def test_out_of_range_physics_dt_falls_back_to_default(self) -> None:
        """Physics dt > 1.0 is out of range and should fall back."""
        with patch.dict(os.environ, {"ISAAC_MCP_PHYSICS_DT": "2.0"}):
            cfg = IsaacMCPSettings.from_env()
        assert cfg.physics_dt == pytest.approx(1.0 / 60.0)

    def test_invalid_headless_falls_back_to_default(self) -> None:
        """Unrecognised string for ISAAC_MCP_HEADLESS_DEFAULT must not crash."""
        with patch.dict(os.environ, {"ISAAC_MCP_HEADLESS_DEFAULT": "maybe"}):
            cfg = IsaacMCPSettings.from_env()
        # Default is True; invalid string → keep default
        assert cfg.headless_default is True

    def test_invalid_rendering_dt_falls_back_to_default(self) -> None:
        with patch.dict(os.environ, {"ISAAC_MCP_RENDERING_DT": "garbage"}):
            cfg = IsaacMCPSettings.from_env()
        assert cfg.rendering_dt == pytest.approx(1.0 / 60.0)
