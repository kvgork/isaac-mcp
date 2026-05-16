"""
Unit tests for scene_asset_tools.

4 tests per tool: happy path, validation error, sim-not-running, downstream exception.
"""

from __future__ import annotations

import sys

import pytest

from isaac_mcp.bridge.sim_app import reset_for_testing
from isaac_mcp.tools.scene_asset_tools import (
    despawn_prim,
    get_assets_root,
    get_prim_pose,
    list_prims,
    load_usd,
    set_prim_pose,
    spawn_prim,
)
from isaac_mcp.utils.operation_result import ErrorCodes


@pytest.fixture(autouse=True)
def reset_sim_singleton():
    from isaac_mcp.bridge.runtime_lock import reset_runtime_lock_for_testing

    reset_for_testing()
    reset_runtime_lock_for_testing()
    yield
    reset_for_testing()
    reset_runtime_lock_for_testing()


@pytest.fixture()
def running_sim():
    """Start sim and return; caller gets a running sim."""
    from isaac_mcp.tools.sim_lifecycle_tools import start_sim

    start_sim(headless=True)
    yield
    reset_for_testing()


# ---------------------------------------------------------------------------
# load_usd
# ---------------------------------------------------------------------------


class TestLoadUsd:
    def test_happy_path(self, running_sim):
        result = load_usd(usd_path="/some/robot.usd", prim_path="/World/Robot")
        assert result.success is True
        assert result.data["prim_path"] == "/World/Robot"

    def test_sim_not_running(self):
        result = load_usd(usd_path="/some/robot.usd", prim_path="/World/Robot")
        assert result.success is False
        assert result.error_code == ErrorCodes.SIM_NOT_RUNNING

    def test_invalid_usd_path(self, running_sim):
        result = load_usd(usd_path="relative/path.usd", prim_path="/World/Robot")
        assert result.success is False
        assert result.error_code == ErrorCodes.INVALID_PARAMETER

    def test_invalid_prim_path(self, running_sim):
        result = load_usd(usd_path="/valid/path.usd", prim_path="no_leading_slash")
        assert result.success is False
        assert result.error_code == ErrorCodes.INVALID_PARAMETER

    def test_downstream_exception(self, running_sim):
        def _explode(usd_path, prim_path):
            raise RuntimeError("nucleus unavailable")

        sys.modules["isaacsim.core.utils.stage"].add_reference_to_stage = _explode
        try:
            result = load_usd(usd_path="/ok/path.usd", prim_path="/World/X")
            assert result.success is False
            assert result.error_code == ErrorCodes.USD_LOAD_FAILED
        finally:
            # Restore the stub
            sys.modules["isaacsim.core.utils.stage"].add_reference_to_stage = (
                lambda usd_path, prim_path: None
            )


# ---------------------------------------------------------------------------
# spawn_prim
# ---------------------------------------------------------------------------


class TestSpawnPrim:
    def test_happy_path_cube(self, running_sim):
        result = spawn_prim(prim_type="Cube", prim_path="/World/NewCube")
        assert result.success is True
        assert result.data["prim_type"] == "Cube"

    def test_sim_not_running(self):
        result = spawn_prim(prim_type="Cube", prim_path="/World/C")
        assert result.success is False
        assert result.error_code == ErrorCodes.SIM_NOT_RUNNING

    def test_invalid_prim_type(self, running_sim):
        result = spawn_prim(prim_type="Cone", prim_path="/World/C")
        assert result.success is False
        assert result.error_code == ErrorCodes.INVALID_PARAMETER

    def test_invalid_prim_path(self, running_sim):
        result = spawn_prim(prim_type="Cube", prim_path="no_slash")
        assert result.success is False
        assert result.error_code == ErrorCodes.INVALID_PARAMETER

    def test_with_position(self, running_sim):
        result = spawn_prim(
            prim_type="Sphere",
            prim_path="/World/NewSphere",
            position=[1.0, 2.0, 3.0],
        )
        assert result.success is True

    def test_invalid_position_wrong_length(self, running_sim):
        result = spawn_prim(
            prim_type="Cube",
            prim_path="/World/X",
            position=[1.0, 2.0],  # only 2 elements
        )
        assert result.success is False
        assert result.error_code == ErrorCodes.INVALID_PARAMETER

    def test_prim_already_exists(self, running_sim):
        """Spawning at existing path returns PRIM_ALREADY_EXISTS."""
        result = spawn_prim(prim_type="Cube", prim_path="/World/TestCube")
        assert result.success is False
        assert result.error_code == ErrorCodes.PRIM_ALREADY_EXISTS


# ---------------------------------------------------------------------------
# despawn_prim
# ---------------------------------------------------------------------------


class TestDespawnPrim:
    def test_happy_path(self, running_sim):
        result = despawn_prim(prim_path="/World/TestCube")
        assert result.success is True

    def test_sim_not_running(self):
        result = despawn_prim(prim_path="/World/X")
        assert result.success is False
        assert result.error_code == ErrorCodes.SIM_NOT_RUNNING

    def test_invalid_prim_path(self, running_sim):
        result = despawn_prim(prim_path="noslash")
        assert result.success is False
        assert result.error_code == ErrorCodes.INVALID_PARAMETER

    def test_prim_not_found(self, running_sim):
        result = despawn_prim(prim_path="/World/DoesNotExist")
        assert result.success is False
        assert result.error_code == ErrorCodes.PRIM_NOT_FOUND


# ---------------------------------------------------------------------------
# set_prim_pose
# ---------------------------------------------------------------------------


class TestSetPrimPose:
    def test_happy_path(self, running_sim):
        result = set_prim_pose(
            prim_path="/World/ValidPrim",
            position=[1.0, 0.0, 0.0],
            orientation=[0.0, 0.0, 0.0, 1.0],
        )
        assert result.success is True
        assert result.data["prim_path"] == "/World/ValidPrim"

    def test_sim_not_running(self):
        result = set_prim_pose(
            prim_path="/World/X",
            position=[0.0, 0.0, 0.0],
            orientation=[0.0, 0.0, 0.0, 1.0],
        )
        assert result.success is False
        assert result.error_code == ErrorCodes.SIM_NOT_RUNNING

    def test_invalid_position(self, running_sim):
        result = set_prim_pose(
            prim_path="/World/ValidPrim",
            position=[1.0, 2.0],  # wrong length
            orientation=[0.0, 0.0, 0.0, 1.0],
        )
        assert result.success is False
        assert result.error_code == ErrorCodes.INVALID_PARAMETER

    def test_invalid_orientation_not_normalised(self, running_sim):
        result = set_prim_pose(
            prim_path="/World/ValidPrim",
            position=[0.0, 0.0, 0.0],
            orientation=[1.0, 1.0, 1.0, 1.0],  # not normalised
        )
        assert result.success is False
        assert result.error_code == ErrorCodes.INVALID_PARAMETER

    def test_prim_not_found(self, running_sim):
        result = set_prim_pose(
            prim_path="/World/Ghost",
            position=[0.0, 0.0, 0.0],
            orientation=[0.0, 0.0, 0.0, 1.0],
        )
        assert result.success is False
        assert result.error_code == ErrorCodes.PRIM_NOT_FOUND


# ---------------------------------------------------------------------------
# get_prim_pose
# ---------------------------------------------------------------------------


class TestGetPrimPose:
    def test_happy_path(self, running_sim):
        result = get_prim_pose(prim_path="/World/ValidPrim")
        assert result.success is True
        assert "position" in result.data
        assert "orientation" in result.data

    def test_sim_not_running(self):
        result = get_prim_pose(prim_path="/World/X")
        assert result.success is False
        assert result.error_code == ErrorCodes.SIM_NOT_RUNNING

    def test_invalid_prim_path(self, running_sim):
        result = get_prim_pose(prim_path="no_slash")
        assert result.success is False
        assert result.error_code == ErrorCodes.INVALID_PARAMETER

    def test_prim_not_found(self, running_sim):
        result = get_prim_pose(prim_path="/World/Ghost")
        assert result.success is False
        assert result.error_code == ErrorCodes.PRIM_NOT_FOUND


# ---------------------------------------------------------------------------
# list_prims
# ---------------------------------------------------------------------------


class TestListPrims:
    def test_happy_path(self, running_sim):
        result = list_prims(root="/World")
        assert result.success is True
        assert "prims" in result.data
        assert isinstance(result.data["prims"], list)

    def test_sim_not_running(self):
        result = list_prims()
        assert result.success is False
        assert result.error_code == ErrorCodes.SIM_NOT_RUNNING

    def test_invalid_root_path(self, running_sim):
        result = list_prims(root="no_slash")
        assert result.success is False
        assert result.error_code == ErrorCodes.INVALID_PARAMETER

    def test_invalid_max_depth(self, running_sim):
        result = list_prims(root="/World", max_depth=0)
        assert result.success is False
        assert result.error_code == ErrorCodes.INVALID_PARAMETER

    def test_root_not_found(self, running_sim):
        result = list_prims(root="/Ghost")
        assert result.success is False
        assert result.error_code == ErrorCodes.PRIM_NOT_FOUND


# ---------------------------------------------------------------------------
# get_assets_root
# ---------------------------------------------------------------------------


class TestGetAssetsRoot:
    def test_happy_path(self, running_sim):
        result = get_assets_root()
        assert result.success is True
        assert "assets_root_path" in result.data
        assert isinstance(result.data["assets_root_path"], str)

    def test_sim_not_running(self):
        result = get_assets_root()
        assert result.success is False
        assert result.error_code == ErrorCodes.SIM_NOT_RUNNING

    def test_downstream_exception(self, running_sim):
        def _raise_error():
            raise RuntimeError("nucleus down")

        sys.modules["isaacsim.storage.native"].get_assets_root_path = _raise_error
        try:
            result = get_assets_root()
            assert result.success is False
        finally:
            sys.modules["isaacsim.storage.native"].get_assets_root_path = (
                lambda: "/isaac-sim/assets"
            )

    def test_returns_non_empty_string(self, running_sim):
        result = get_assets_root()
        assert result.success is True
        assert len(result.data["assets_root_path"]) > 0
