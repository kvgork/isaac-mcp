"""
Shared pytest fixtures for isaac-mcp unit tests.

Installs sys.modules stubs for isaacsim, omni, pxr, isaaclab, and gymnasium
so unit tests can import tool/bridge modules without a real Isaac Sim install.
"""

import sys
import types

import pytest


def _stub_module(name: str) -> types.ModuleType:
    m = types.ModuleType(name)
    sys.modules[name] = m
    return m


@pytest.fixture(autouse=True, scope="session")
def _mock_isaac_modules():
    # Pre-populate sys.modules so `from isaacsim... import X` works in unit tests.
    for name in [
        "isaacsim",
        "isaacsim.core",
        "isaacsim.core.api",
        "isaacsim.core.api.world",
        "isaacsim.core.utils",
        "isaacsim.core.utils.stage",
        "isaacsim.sensors",
        "isaacsim.sensors.rtx",
        "isaacsim.storage",
        "isaacsim.storage.native",
        "omni",
        "omni.kit",
        "omni.kit.app",
        "pxr",
        "isaaclab",
        "isaaclab.envs",
        "gymnasium",
    ]:
        _stub_module(name)

    sys.modules["isaacsim"].SimulationApp = lambda *a, **kw: types.SimpleNamespace(
        close=lambda: None, update=lambda: None
    )
    yield
