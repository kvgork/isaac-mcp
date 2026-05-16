"""
Unit tests for simulation state tools (Phase 4b).

Covers: play, pause, stop, set_physics_params, get_isaac_logs,
        get_physics_state, get_joint_config.
"""

from __future__ import annotations

import sys
import types

import pytest

from isaac_mcp.bridge.sim_app import SimAppManager, reset_for_testing
from isaac_mcp.tools.sim_state_tools import (
    get_isaac_logs,
    get_joint_config,
    get_physics_state,
    pause,
    play,
    set_physics_params,
    stop,
)


def _full_world_stub():
    """Create a fully-featured world stub with physics context."""
    return types.SimpleNamespace(
        reset=lambda: None,
        step=lambda render=True: None,
        play=lambda: None,
        pause=lambda: None,
        stop=lambda: None,
        is_playing=lambda: False,
        is_paused=lambda: False,
        is_stopped=lambda: True,
        current_time=0.0,
        get_physics_context=lambda: types.SimpleNamespace(
            set_gravity=lambda g: None,
            get_gravity=lambda: (0.0, -9.81, 0.0),
            set_physics_dt=lambda dt: None,
            get_physics_dt=lambda: 1 / 60,
            set_solver_type=lambda t: None,
            set_num_position_iterations=lambda n: None,
            set_num_velocity_iterations=lambda n: None,
        ),
    )


@pytest.fixture(autouse=True)
def _reset_sim():
    reset_for_testing()
    # Ensure World stub is always the full-featured version
    sys.modules["isaacsim.core.api.world"].World = (
        lambda physics_dt=1 / 60, rendering_dt=1 / 60: _full_world_stub()
    )
    yield
    reset_for_testing()


def _start_sim():
    sim = SimAppManager()
    sim._app = object()
    sim._headless = True
    sim._physics_dt = 1 / 60
    sim._rendering_dt = 1 / 60
    sim._terminal = False


# ─────────────────────────────── play ──────────────────────────────


class TestPlay:
    def test_sim_not_running(self):
        result = play()
        assert not result.success
        assert result.error_code == "SIM_NOT_RUNNING"

    def test_happy_path(self):
        _start_sim()
        result = play()
        assert result.success
        assert result.data["state"] == "playing"


# ─────────────────────────────── pause ──────────────────────────────


class TestPause:
    def test_sim_not_running(self):
        result = pause()
        assert not result.success
        assert result.error_code == "SIM_NOT_RUNNING"

    def test_happy_path(self):
        _start_sim()
        result = pause()
        assert result.success
        assert result.data["state"] == "paused"


# ─────────────────────────────── stop ──────────────────────────────


class TestStop:
    def test_sim_not_running(self):
        result = stop()
        assert not result.success
        assert result.error_code == "SIM_NOT_RUNNING"

    def test_happy_path(self):
        _start_sim()
        result = stop()
        assert result.success
        assert result.data["state"] == "stopped"


# ─────────────────────────────── set_physics_params ──────────────────────────


class TestSetPhysicsParams:
    def test_sim_not_running(self):
        result = set_physics_params(gravity=[0, -9.81, 0])
        assert not result.success
        assert result.error_code == "SIM_NOT_RUNNING"

    def test_no_params_returns_error(self):
        _start_sim()
        result = set_physics_params()
        assert not result.success
        assert result.error_code == "PHYSICS_PARAMS_INVALID"

    def test_set_gravity(self):
        _start_sim()
        result = set_physics_params(gravity=[0.0, -9.81, 0.0])
        assert result.success
        assert "gravity" in result.data["updated"]

    def test_set_dt(self):
        _start_sim()
        result = set_physics_params(dt=1 / 120)
        assert result.success
        assert "dt" in result.data["updated"]

    def test_set_solver_iterations(self):
        _start_sim()
        result = set_physics_params(solver_position_iterations=4)
        assert result.success

    def test_invalid_gravity_dim(self):
        _start_sim()
        result = set_physics_params(gravity=[0.0, -9.81])
        assert not result.success
        assert result.error_code == "PHYSICS_PARAMS_INVALID"

    def test_invalid_dt_negative(self):
        _start_sim()
        result = set_physics_params(dt=-0.01)
        assert not result.success
        assert result.error_code == "PHYSICS_PARAMS_INVALID"

    def test_invalid_solver_iterations_out_of_range(self):
        _start_sim()
        result = set_physics_params(solver_position_iterations=300)
        assert not result.success
        assert result.error_code == "PHYSICS_PARAMS_INVALID"

    def test_invalid_solver_iterations_zero(self):
        _start_sim()
        result = set_physics_params(solver_velocity_iterations=0)
        assert not result.success
        assert result.error_code == "PHYSICS_PARAMS_INVALID"

    def test_set_multiple_params(self):
        _start_sim()
        result = set_physics_params(gravity=[0, -9.81, 0], dt=1 / 60, solver_position_iterations=8)
        assert result.success
        assert len(result.data["updated"]) == 3


# ─────────────────────────────── get_isaac_logs ──────────────────────────────


class TestGetIsaacLogs:
    def test_happy_path_default(self):
        result = get_isaac_logs()
        assert result.success
        assert "lines" in result.data
        assert "count" in result.data
        assert result.data["level_filter"] == "INFO"

    def test_debug_level(self):
        result = get_isaac_logs(level="DEBUG")
        assert result.success
        assert result.data["level_filter"] == "DEBUG"

    def test_warning_level(self):
        result = get_isaac_logs(level="WARNING")
        assert result.success

    def test_invalid_level(self):
        result = get_isaac_logs(level="VERBOSE")
        assert not result.success
        assert result.error_code == "INVALID_PARAMETER"

    def test_invalid_max_lines(self):
        result = get_isaac_logs(max_lines=0)
        assert not result.success
        assert result.error_code == "INVALID_PARAMETER"

    def test_max_lines_applied(self):
        result = get_isaac_logs(max_lines=5)
        assert result.success
        assert len(result.data["lines"]) <= 5

    def test_case_insensitive_level(self):
        result = get_isaac_logs(level="error")
        assert result.success
        assert result.data["level_filter"] == "ERROR"


# ─────────────────────────────── get_physics_state ──────────────────────────


class TestGetPhysicsState:
    def test_sim_not_running(self):
        result = get_physics_state()
        assert not result.success
        assert result.error_code == "SIM_NOT_RUNNING"

    def test_happy_path(self):
        _start_sim()
        result = get_physics_state()
        assert result.success
        data = result.data
        assert "is_playing" in data
        assert "is_paused" in data
        assert "is_stopped" in data
        assert "physics_dt" in data
        assert "gravity" in data
        assert "sim_time" in data

    def test_physics_dt_present(self):
        _start_sim()
        result = get_physics_state()
        assert result.success
        assert result.data["physics_dt"] is not None


# ─────────────────────────────── get_joint_config ──────────────────────────


class TestGetJointConfig:
    def test_sim_not_running(self):
        result = get_joint_config("/World/Robot")
        assert not result.success
        assert result.error_code == "SIM_NOT_RUNNING"

    def test_happy_path(self):
        _start_sim()
        result = get_joint_config("/World/ValidPrim")
        assert result.success
        data = result.data
        assert "names" in data
        assert "lower_limits" in data
        assert "upper_limits" in data
        assert "max_efforts" in data
        assert "max_velocities" in data
        assert "stiffness" in data
        assert "damping" in data

    def test_prim_not_found(self):
        _start_sim()
        result = get_joint_config("/World/NoRobot")
        assert not result.success
        assert result.error_code == "PRIM_NOT_FOUND"

    def test_invalid_prim_path(self):
        _start_sim()
        result = get_joint_config("bad_path")
        assert not result.success
        assert result.error_code == "INVALID_PARAMETER"
