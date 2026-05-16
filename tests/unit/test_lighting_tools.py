"""
Unit tests for lighting tools (Phase 4b).

Covers: create_light, modify_light.
"""

from __future__ import annotations

import pytest

from isaac_mcp.bridge.sim_app import SimAppManager, reset_for_testing
from isaac_mcp.tools.lighting_tools import create_light, modify_light


@pytest.fixture(autouse=True)
def _reset_sim():
    reset_for_testing()
    yield
    reset_for_testing()


def _start_sim():
    sim = SimAppManager()
    sim._app = object()
    sim._headless = True
    sim._physics_dt = 1 / 60
    sim._rendering_dt = 1 / 60
    sim._terminal = False


# ─────────────────────────────── create_light ──────────────────────────────


class TestCreateLight:
    def test_sim_not_running_returns_error(self):
        result = create_light("/World/Light")
        assert not result.success
        assert result.error_code == "SIM_NOT_RUNNING"

    def test_happy_path_default(self):
        _start_sim()
        result = create_light("/World/SunLight")
        assert result.success
        assert result.data["prim_path"] == "/World/SunLight"
        assert result.data["light_type"] == "Distant"

    def test_sphere_light(self):
        _start_sim()
        result = create_light("/World/SpotLight", light_type="Sphere", intensity=500.0)
        assert result.success
        assert result.data["light_type"] == "Sphere"
        assert result.data["intensity"] == 500.0

    def test_dome_light(self):
        _start_sim()
        result = create_light("/World/Sky", light_type="Dome")
        assert result.success

    def test_invalid_light_type(self):
        _start_sim()
        result = create_light("/World/BadLight", light_type="Laser")
        assert not result.success
        assert result.error_code == "LIGHT_TYPE_INVALID"

    def test_invalid_prim_path(self):
        _start_sim()
        result = create_light("no_slash")
        assert not result.success
        assert result.error_code == "INVALID_PARAMETER"

    def test_invalid_color_dim(self):
        _start_sim()
        result = create_light("/World/Light", color=[1.0, 0.5])  # only 2 elements
        assert not result.success
        assert result.error_code == "INVALID_PARAMETER"

    def test_with_position(self):
        _start_sim()
        result = create_light("/World/Light", position=[1.0, 2.0, 3.0])
        assert result.success

    def test_custom_color(self):
        _start_sim()
        result = create_light("/World/RedLight", color=[1.0, 0.0, 0.0])
        assert result.success
        assert result.data["color"] == [1.0, 0.0, 0.0]


# ─────────────────────────────── modify_light ──────────────────────────────


class TestModifyLight:
    def test_sim_not_running_returns_error(self):
        result = modify_light("/World/Light", intensity=100.0)
        assert not result.success
        assert result.error_code == "SIM_NOT_RUNNING"

    def test_no_params_returns_error(self):
        _start_sim()
        result = modify_light("/World/Light")
        assert not result.success
        assert result.error_code == "INVALID_PARAMETER"

    def test_invalid_prim_path(self):
        _start_sim()
        result = modify_light("bad_path", intensity=100.0)
        assert not result.success
        assert result.error_code == "INVALID_PARAMETER"

    def test_prim_not_found(self):
        _start_sim()
        result = modify_light("/World/NonExistentLight", intensity=100.0)
        assert not result.success
        assert result.error_code == "PRIM_NOT_FOUND"

    def test_modify_valid_prim_intensity(self):
        _start_sim()
        result = modify_light("/World/ValidPrim", intensity=2000.0)
        assert result.success
        assert result.data["intensity"] == 2000.0

    def test_modify_color(self):
        _start_sim()
        result = modify_light("/World/ValidPrim", color=[0.5, 0.5, 1.0])
        assert result.success
        assert result.data["color"] == [0.5, 0.5, 1.0]

    def test_modify_position(self):
        _start_sim()
        result = modify_light("/World/ValidPrim", position=[1.0, 2.0, 3.0])
        assert result.success
        assert "position" in result.data

    def test_modify_invalid_color_dim(self):
        _start_sim()
        result = modify_light("/World/ValidPrim", color=[1.0, 0.0])  # 2 elements
        assert not result.success
        assert result.error_code == "INVALID_PARAMETER"
