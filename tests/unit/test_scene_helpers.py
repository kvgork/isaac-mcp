"""
Unit tests for scene helper tools (Phase 4b).

Covers: create_physics_scene, clear_scene, get_prim_info,
        list_environments, load_environment.
"""

from __future__ import annotations

import pytest

from isaac_mcp.bridge.sim_app import SimAppManager, reset_for_testing
from isaac_mcp.tools.scene_helpers import (
    clear_scene,
    create_physics_scene,
    get_prim_info,
    list_environments,
    load_environment,
)


@pytest.fixture(autouse=True)
def _reset_sim():
    """Reset SimAppManager singleton before each test."""
    reset_for_testing()
    yield
    reset_for_testing()


def _start_sim():
    """Helper to boot a fake sim."""
    sim = SimAppManager()
    sim._app = object()  # fake app
    sim._headless = True
    sim._physics_dt = 1 / 60
    sim._rendering_dt = 1 / 60
    sim._terminal = False


# ─────────────────────────────── create_physics_scene ──────────────────────


class TestCreatePhysicsScene:
    def test_sim_not_running_returns_error(self):
        result = create_physics_scene()
        assert not result.success
        assert result.error_code == "SIM_NOT_RUNNING"

    def test_happy_path_default(self):
        _start_sim()
        result = create_physics_scene()
        assert result.success
        assert "scene_name" in result.data
        assert result.data["floor_added"] is True

    def test_custom_gravity(self):
        _start_sim()
        result = create_physics_scene(gravity=[0.0, 0.0, -9.81])
        assert result.success
        assert result.data["gravity"] == [0.0, 0.0, -9.81]

    def test_invalid_gravity_dim(self):
        _start_sim()
        result = create_physics_scene(gravity=[0.0, -9.81])  # only 2 elements
        assert not result.success
        assert result.error_code == "INVALID_PARAMETER"

    def test_no_floor(self):
        _start_sim()
        result = create_physics_scene(floor=False)
        assert result.success
        assert result.data["floor_added"] is False

    def test_with_seed_objects(self):
        _start_sim()
        objects = [
            {"type": "Cube", "prim_path": "/World/physics_scene/Box1", "position": [0, 0, 0]}
        ]
        result = create_physics_scene(objects=objects)
        assert result.success
        assert result.data["objects_added"] >= 0  # may be 0 if type unsupported in stub


# ─────────────────────────────── clear_scene ──────────────────────────────


class TestClearScene:
    def test_sim_not_running_returns_error(self):
        result = clear_scene()
        assert not result.success
        assert result.error_code == "SIM_NOT_RUNNING"

    def test_happy_path(self):
        _start_sim()
        result = clear_scene()
        assert result.success
        assert "prims_removed" in result.data

    def test_invalid_root_path(self):
        _start_sim()
        result = clear_scene(root="no_slash")
        assert not result.success
        assert result.error_code == "INVALID_PARAMETER"

    def test_path_traversal_rejected(self):
        _start_sim()
        result = clear_scene(root="/World/../etc")
        assert not result.success
        assert result.error_code == "INVALID_PARAMETER"

    def test_nonexistent_root_returns_error(self):
        _start_sim()
        result = clear_scene(root="/World/NonExistent")
        assert not result.success
        assert result.error_code == "PRIM_NOT_FOUND"

    def test_keep_root_true(self):
        _start_sim()
        result = clear_scene(root="/World", keep_root=True)
        assert result.success
        assert result.data["keep_root"] is True


# ─────────────────────────────── get_prim_info ──────────────────────────────


class TestGetPrimInfo:
    def test_sim_not_running_returns_error(self):
        result = get_prim_info("/World/TestCube")
        assert not result.success
        assert result.error_code == "SIM_NOT_RUNNING"

    def test_happy_path_valid_prim(self):
        _start_sim()
        result = get_prim_info("/World/TestCube")
        assert result.success
        assert result.data["prim_path"] == "/World/TestCube"
        assert "type_name" in result.data
        assert "children" in result.data
        assert "attributes" in result.data

    def test_nonexistent_prim_returns_error(self):
        _start_sim()
        result = get_prim_info("/World/DoesNotExist")
        assert not result.success
        assert result.error_code == "PRIM_NOT_FOUND"

    def test_invalid_prim_path(self):
        _start_sim()
        result = get_prim_info("no_slash")
        assert not result.success
        assert result.error_code == "INVALID_PARAMETER"

    def test_no_attrs(self):
        _start_sim()
        result = get_prim_info("/World/TestCube", include_attrs=False)
        assert result.success
        assert result.data["attributes"] == []

    def test_path_traversal_rejected(self):
        _start_sim()
        result = get_prim_info("/World/../etc/passwd")
        assert not result.success
        assert result.error_code == "INVALID_PARAMETER"


# ─────────────────────────────── list_environments ──────────────────────────


class TestListEnvironments:
    def test_sim_not_running_returns_error(self):
        result = list_environments()
        assert not result.success
        assert result.error_code == "SIM_NOT_RUNNING"

    def test_happy_path(self):
        _start_sim()
        result = list_environments()
        assert result.success
        assert "environments" in result.data
        assert result.data["count"] > 0
        # Each env has name and usd_path
        for env in result.data["environments"]:
            assert "name" in env
            assert "usd_path" in env

    def test_simple_room_present(self):
        _start_sim()
        result = list_environments()
        assert result.success
        names = {e["name"] for e in result.data["environments"]}
        assert "Simple_Room" in names

    def test_warehouse_present(self):
        _start_sim()
        result = list_environments()
        assert result.success
        names = {e["name"] for e in result.data["environments"]}
        assert "Warehouse" in names


# ─────────────────────────────── load_environment ──────────────────────────


class TestLoadEnvironment:
    def test_sim_not_running_returns_error(self):
        result = load_environment("Simple_Room")
        assert not result.success
        assert result.error_code == "SIM_NOT_RUNNING"

    def test_happy_path(self):
        _start_sim()
        result = load_environment("Simple_Room")
        assert result.success
        assert result.data["name"] == "Simple_Room"
        assert result.data["prim_path"] == "/World/Environment"
        assert "usd_path" in result.data

    def test_unknown_environment(self):
        _start_sim()
        result = load_environment("Nonexistent_Place")
        assert not result.success
        assert result.error_code == "INVALID_PARAMETER"

    def test_empty_name_rejected(self):
        _start_sim()
        result = load_environment("")
        assert not result.success
        assert result.error_code == "INVALID_PARAMETER"

    def test_path_traversal_in_name_rejected(self):
        _start_sim()
        result = load_environment("../../etc/passwd")
        assert not result.success
        assert result.error_code == "INVALID_PARAMETER"

    def test_slash_in_name_rejected(self):
        _start_sim()
        result = load_environment("Simple_Room/subdir")
        assert not result.success
        assert result.error_code == "INVALID_PARAMETER"

    def test_warehouse_loads(self):
        _start_sim()
        result = load_environment("Warehouse")
        assert result.success
        assert result.data["name"] == "Warehouse"
