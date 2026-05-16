"""
Unit tests for robot tools (Phase 4b).

Covers: clone_prim, create_robot, list_available_robots, refresh_robot_library,
        get_robot_info, set_joint_positions, get_joint_positions.
"""

from __future__ import annotations

import pytest

from isaac_mcp.bridge.sim_app import SimAppManager, reset_for_testing
from isaac_mcp.tools.robot_tools import (
    clone_prim,
    create_robot,
    get_joint_positions,
    get_robot_info,
    list_available_robots,
    refresh_robot_library,
    set_joint_positions,
)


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


# ─────────────────────────────── clone_prim ──────────────────────────────


class TestClonePrim:
    def test_sim_not_running(self):
        result = clone_prim("/World/A", "/World/B")
        assert not result.success
        assert result.error_code == "SIM_NOT_RUNNING"

    def test_happy_path(self):
        _start_sim()
        result = clone_prim("/World/TestCube", "/World/TestCubeClone")
        assert result.success
        assert result.data["source_prim_path"] == "/World/TestCube"
        assert result.data["dest_prim_path"] == "/World/TestCubeClone"

    def test_source_not_found(self):
        _start_sim()
        result = clone_prim("/World/NotExist", "/World/Clone")
        assert not result.success
        assert result.error_code == "PRIM_NOT_FOUND"

    def test_dest_already_exists(self):
        _start_sim()
        result = clone_prim("/World/TestCube", "/World/ValidPrim")
        assert not result.success
        assert result.error_code == "PRIM_ALREADY_EXISTS"

    def test_invalid_source_path(self):
        _start_sim()
        result = clone_prim("bad_path", "/World/Clone")
        assert not result.success
        assert result.error_code == "INVALID_PARAMETER"

    def test_invalid_dest_path(self):
        _start_sim()
        result = clone_prim("/World/TestCube", "bad_dest")
        assert not result.success
        assert result.error_code == "INVALID_PARAMETER"

    def test_with_position(self):
        _start_sim()
        result = clone_prim("/World/TestCube", "/World/TestCubeClone2", position=[1.0, 2.0, 3.0])
        assert result.success

    def test_invalid_orientation_dim(self):
        _start_sim()
        result = clone_prim("/World/TestCube", "/World/C", orientation=[0.0, 0.0, 1.0])  # 3 not 4
        assert not result.success
        assert result.error_code == "INVALID_PARAMETER"


# ─────────────────────────────── create_robot ──────────────────────────────


class TestCreateRobot:
    def test_sim_not_running(self):
        result = create_robot("franka", "/World/Franka")
        assert not result.success
        assert result.error_code == "SIM_NOT_RUNNING"

    def test_happy_path_franka(self):
        _start_sim()
        result = create_robot("franka", "/World/Franka")
        assert result.success
        assert result.data["robot_type"] == "franka"
        assert result.data["prim_path"] == "/World/Franka"
        assert "usd_path" in result.data

    def test_happy_path_jetbot(self):
        _start_sim()
        result = create_robot("jetbot", "/World/Jetbot")
        assert result.success

    def test_invalid_robot_type(self):
        _start_sim()
        result = create_robot("r2d2", "/World/R2D2")
        assert not result.success
        assert result.error_code == "ROBOT_TYPE_INVALID"

    def test_invalid_prim_path(self):
        _start_sim()
        result = create_robot("franka", "no_slash")
        assert not result.success
        assert result.error_code == "INVALID_PARAMETER"

    def test_with_position(self):
        _start_sim()
        result = create_robot("franka", "/World/Franka2", position=[1.0, 0.0, 0.0])
        assert result.success
        assert result.data["position"] == [1.0, 0.0, 0.0]

    def test_invalid_position_dim(self):
        _start_sim()
        result = create_robot("franka", "/World/Franka3", position=[0.0, 0.0])
        assert not result.success
        assert result.error_code == "INVALID_PARAMETER"


# ─────────────────────────────── list_available_robots ──────────────────────


class TestListAvailableRobots:
    def test_sim_not_running(self):
        result = list_available_robots()
        assert not result.success
        assert result.error_code == "SIM_NOT_RUNNING"

    def test_happy_path(self):
        _start_sim()
        result = list_available_robots()
        assert result.success
        assert "robots" in result.data
        assert result.data["count"] > 0

    def test_franka_in_list(self):
        _start_sim()
        result = list_available_robots()
        names = {r["name"] for r in result.data["robots"]}
        assert "franka" in names

    def test_all_known_robots_present(self):
        _start_sim()
        result = list_available_robots()
        names = {r["name"] for r in result.data["robots"]}
        expected = {"franka", "jetbot", "carter", "ur5", "ur10", "kinova"}
        assert expected.issubset(names)


# ─────────────────────────────── refresh_robot_library ──────────────────────


class TestRefreshRobotLibrary:
    def test_sim_not_running(self):
        result = refresh_robot_library()
        assert not result.success
        assert result.error_code == "SIM_NOT_RUNNING"

    def test_happy_path_returns_list(self):
        _start_sim()
        result = refresh_robot_library()
        assert result.success
        assert "robots" in result.data
        assert result.data["count"] > 0

    def test_franka_present(self):
        _start_sim()
        result = refresh_robot_library()
        names = {r["name"] for r in result.data["robots"]}
        assert "franka" in names


# ─────────────────────────────── get_robot_info ──────────────────────────────


class TestGetRobotInfo:
    def test_sim_not_running(self):
        result = get_robot_info("/World/Franka")
        assert not result.success
        assert result.error_code == "SIM_NOT_RUNNING"

    def test_happy_path(self):
        _start_sim()
        result = get_robot_info("/World/ValidPrim")
        assert result.success
        assert "dof_count" in result.data
        assert "joint_names" in result.data

    def test_prim_not_found(self):
        _start_sim()
        result = get_robot_info("/World/NoRobot")
        assert not result.success
        assert result.error_code == "PRIM_NOT_FOUND"

    def test_invalid_prim_path(self):
        _start_sim()
        result = get_robot_info("bad_path")
        assert not result.success
        assert result.error_code == "INVALID_PARAMETER"


# ─────────────────────────────── set_joint_positions ──────────────────────────


class TestSetJointPositions:
    def test_sim_not_running(self):
        result = set_joint_positions("/World/Franka", [0.0] * 7)
        assert not result.success
        assert result.error_code == "SIM_NOT_RUNNING"

    def test_happy_path(self):
        _start_sim()
        result = set_joint_positions("/World/ValidPrim", [0.0] * 7)
        assert result.success
        assert "positions_set" in result.data

    def test_invalid_prim_path(self):
        _start_sim()
        result = set_joint_positions("bad", [0.0] * 7)
        assert not result.success
        assert result.error_code == "INVALID_PARAMETER"

    def test_empty_positions(self):
        _start_sim()
        result = set_joint_positions("/World/ValidPrim", [])
        assert not result.success
        assert result.error_code == "INVALID_PARAMETER"

    def test_wrong_dof_count(self):
        _start_sim()
        # Stub has dof_count=7, pass 3 positions
        result = set_joint_positions("/World/ValidPrim", [0.0, 0.0, 0.0])
        assert not result.success
        assert result.error_code == "JOINT_DIM_MISMATCH"


# ─────────────────────────────── get_joint_positions ──────────────────────────


class TestGetJointPositions:
    def test_sim_not_running(self):
        result = get_joint_positions("/World/Franka")
        assert not result.success
        assert result.error_code == "SIM_NOT_RUNNING"

    def test_happy_path(self):
        _start_sim()
        result = get_joint_positions("/World/ValidPrim")
        assert result.success
        assert "joint_positions" in result.data
        assert isinstance(result.data["joint_positions"], list)

    def test_invalid_prim_path(self):
        _start_sim()
        result = get_joint_positions("bad")
        assert not result.success
        assert result.error_code == "INVALID_PARAMETER"
