"""
Isaac MCP configuration.

Reads settings from environment variables (ISAAC_MCP_* prefix).
Never crashes — invalid values fall back to defaults with a warning log.
"""

import logging
import os
from pathlib import Path

from pydantic import BaseModel, Field

_log = logging.getLogger("isaac_mcp.config")


class IsaacMCPSettings(BaseModel):
    """Settings for the Isaac MCP server."""

    headless_default: bool = True
    physics_dt: float = Field(default=1.0 / 60.0, gt=0.0, le=1.0)
    rendering_dt: float = Field(default=1.0 / 60.0, gt=0.0, le=1.0)
    lab_workspace: Path = Field(default_factory=lambda: Path.home() / "IsaacLab")
    train_log_root: Path = Field(default_factory=lambda: Path.home() / "isaac-mcp-logs")
    lock_path: Path = Path("/tmp/isaac-mcp.lock")

    @classmethod
    def from_env(cls) -> "IsaacMCPSettings":
        """
        Build settings from ISAAC_MCP_* environment variables.

        Never raises — invalid values are ignored and the default is used instead.
        """
        kwargs: dict = {}

        # ISAAC_MCP_HEADLESS_DEFAULT: "true" / "false" / "1" / "0"
        raw_headless = os.environ.get("ISAAC_MCP_HEADLESS_DEFAULT")
        if raw_headless is not None:
            if raw_headless.strip().lower() in ("true", "1", "yes"):
                kwargs["headless_default"] = True
            elif raw_headless.strip().lower() in ("false", "0", "no"):
                kwargs["headless_default"] = False
            else:
                _log.warning(
                    "ISAAC_MCP_HEADLESS_DEFAULT=%r is not a valid bool; using default True",
                    raw_headless,
                )

        # ISAAC_MCP_PHYSICS_DT: positive float
        raw_physics = os.environ.get("ISAAC_MCP_PHYSICS_DT")
        if raw_physics is not None:
            try:
                val = float(raw_physics)
                if 0.0 < val <= 1.0:
                    kwargs["physics_dt"] = val
                else:
                    _log.warning(
                        "ISAAC_MCP_PHYSICS_DT=%r out of range (0, 1]; using default", raw_physics
                    )
            except ValueError:
                _log.warning(
                    "ISAAC_MCP_PHYSICS_DT=%r is not a valid float; using default", raw_physics
                )

        # ISAAC_MCP_RENDERING_DT: positive float
        raw_rendering = os.environ.get("ISAAC_MCP_RENDERING_DT")
        if raw_rendering is not None:
            try:
                val = float(raw_rendering)
                if 0.0 < val <= 1.0:
                    kwargs["rendering_dt"] = val
                else:
                    _log.warning(
                        "ISAAC_MCP_RENDERING_DT=%r out of range (0, 1]; using default",
                        raw_rendering,
                    )
            except ValueError:
                _log.warning(
                    "ISAAC_MCP_RENDERING_DT=%r is not a valid float; using default", raw_rendering
                )

        # ISAAC_MCP_LAB_WORKSPACE: path string
        raw_lab = os.environ.get("ISAAC_MCP_LAB_WORKSPACE")
        if raw_lab is not None:
            kwargs["lab_workspace"] = Path(raw_lab)

        # ISAAC_MCP_TRAIN_LOG_ROOT: path string
        raw_log_root = os.environ.get("ISAAC_MCP_TRAIN_LOG_ROOT")
        if raw_log_root is not None:
            kwargs["train_log_root"] = Path(raw_log_root)

        # ISAAC_MCP_LOCK_PATH: path string
        raw_lock = os.environ.get("ISAAC_MCP_LOCK_PATH")
        if raw_lock is not None:
            kwargs["lock_path"] = Path(raw_lock)

        try:
            return cls(**kwargs)
        except Exception as exc:
            _log.warning("Failed to build IsaacMCPSettings from env (%s); using defaults", exc)
            return cls()
