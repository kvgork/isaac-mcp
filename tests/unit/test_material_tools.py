"""
Unit tests for material tools (Phase 4b).

Covers: create_material, apply_material.
"""

from __future__ import annotations

import pytest

from isaac_mcp.bridge.sim_app import SimAppManager, reset_for_testing
from isaac_mcp.tools.material_tools import apply_material, create_material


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


# ─────────────────────────────── create_material ──────────────────────────────


class TestCreateMaterial:
    def test_sim_not_running(self):
        result = create_material("/World/Mat")
        assert not result.success
        assert result.error_code == "SIM_NOT_RUNNING"

    def test_happy_path_omni_pbr(self):
        _start_sim()
        result = create_material("/World/Mat1", material_type="OmniPBR")
        assert result.success
        assert result.data["material_type"] == "OmniPBR"
        assert result.data["prim_path"] == "/World/Mat1"

    def test_happy_path_omni_glass(self):
        _start_sim()
        result = create_material("/World/Mat2", material_type="OmniGlass")
        assert result.success
        assert result.data["material_type"] == "OmniGlass"

    def test_happy_path_usd_preview_surface(self):
        _start_sim()
        result = create_material("/World/Mat3", material_type="UsdPreviewSurface")
        assert result.success

    def test_invalid_material_type(self):
        _start_sim()
        result = create_material("/World/Mat", material_type="MagicShader")
        assert not result.success
        assert result.error_code == "MATERIAL_TYPE_INVALID"

    def test_invalid_prim_path(self):
        _start_sim()
        result = create_material("no_slash")
        assert not result.success
        assert result.error_code == "INVALID_PARAMETER"

    def test_invalid_base_color_dim(self):
        _start_sim()
        result = create_material("/World/Mat", base_color=[1.0, 0.0])  # 2 not 3
        assert not result.success
        assert result.error_code == "INVALID_PARAMETER"

    def test_custom_color_stored(self):
        _start_sim()
        result = create_material("/World/Mat4", base_color=[0.2, 0.4, 0.6])
        assert result.success
        assert result.data["base_color"] == [0.2, 0.4, 0.6]

    def test_roughness_and_metallic(self):
        _start_sim()
        result = create_material("/World/Mat5", roughness=0.8, metallic=0.1)
        assert result.success
        assert result.data["roughness"] == 0.8
        assert result.data["metallic"] == 0.1


# ─────────────────────────────── apply_material ──────────────────────────────


class TestApplyMaterial:
    def test_sim_not_running(self):
        result = apply_material("/World/Cube", "/World/Mat")
        assert not result.success
        assert result.error_code == "SIM_NOT_RUNNING"

    def test_happy_path(self):
        _start_sim()
        result = apply_material("/World/ValidPrim", "/World/Material")
        assert result.success
        assert result.data["prim_path"] == "/World/ValidPrim"
        assert result.data["material_prim_path"] == "/World/Material"

    def test_target_prim_not_found(self):
        _start_sim()
        result = apply_material("/World/NotExist", "/World/Material")
        assert not result.success
        assert result.error_code == "PRIM_NOT_FOUND"

    def test_material_prim_not_found(self):
        _start_sim()
        result = apply_material("/World/ValidPrim", "/World/NoMaterial")
        assert not result.success
        assert result.error_code == "PRIM_NOT_FOUND"

    def test_invalid_prim_path(self):
        _start_sim()
        result = apply_material("bad_path", "/World/Mat")
        assert not result.success
        assert result.error_code == "INVALID_PARAMETER"

    def test_invalid_material_path(self):
        _start_sim()
        result = apply_material("/World/ValidPrim", "bad_mat")
        assert not result.success
        assert result.error_code == "INVALID_PARAMETER"
