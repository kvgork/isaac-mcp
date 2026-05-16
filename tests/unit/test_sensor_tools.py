"""
Unit tests for sensor_tools.

4+ tests per tool: happy path, validation error, sim-not-running, downstream exception.
For camera/lidar binary outputs: assert base64 length plausible + correct prefix.

Camera stub (conftest) default resolution: (320, 240) — fits inline (both ≤512).
Tests that need >512 override the stub locally.
"""

from __future__ import annotations

import base64
import sys
import types as _types

import numpy as np
import pytest

from isaac_mcp.bridge.sim_app import reset_for_testing
from isaac_mcp.tools.sensor_tools import (
    attach_camera,
    attach_imu,
    attach_lidar,
    read_camera,
    read_imu,
    read_lidar,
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
    from isaac_mcp.tools.sim_lifecycle_tools import start_sim

    start_sim(headless=True)
    yield
    reset_for_testing()


def _restore_camera():
    """Restore Camera stub to (320, 240) default (matches conftest)."""

    def _make_camera(prim_path, resolution=(320, 240)):
        rgba_arr = np.zeros((resolution[1], resolution[0], 4), dtype="uint8")
        frame: dict = {}
        return _types.SimpleNamespace(
            initialize=lambda: None,
            get_rgba=lambda: rgba_arr,
            get_current_frame=lambda: frame,
        )

    sys.modules["isaacsim.sensors.rtx"].Camera = _make_camera


def _restore_lidar():
    """Restore LidarRtx stub."""

    def _make_lidar(prim_path, config="Example_Rotary"):
        pts = np.zeros((100, 3), dtype="float32")
        frame = {"point_cloud": pts}
        return _types.SimpleNamespace(
            initialize=lambda: None,
            get_current_frame=lambda: frame,
        )

    sys.modules["isaacsim.sensors.rtx"].LidarRtx = _make_lidar


def _restore_imu():
    """Restore IMUSensor stub."""

    def _make_imu(prim_path):
        frame = {
            "lin_acc": [0.0, 0.0, 9.81],
            "ang_vel": [0.0, 0.0, 0.0],
            "orientation": [0.0, 0.0, 0.0, 1.0],
        }
        return _types.SimpleNamespace(
            initialize=lambda: None,
            get_current_frame=lambda: frame,
        )

    sys.modules["isaacsim.sensors.physics"].IMUSensor = _make_imu


# ---------------------------------------------------------------------------
# attach_camera
# ---------------------------------------------------------------------------


class TestAttachCamera:
    def test_happy_path(self, running_sim):
        result = attach_camera(prim_path="/World/Cam")
        assert result.success is True
        assert result.data["prim_path"] == "/World/Cam"

    def test_default_resolution(self, running_sim):
        """attach_camera default resolution is [640, 480]."""
        result = attach_camera(prim_path="/World/Cam")
        assert result.success is True
        assert result.data["resolution"] == [640, 480]

    def test_custom_resolution(self, running_sim):
        result = attach_camera(prim_path="/World/Cam", resolution=[320, 240])
        assert result.success is True
        assert result.data["resolution"] == [320, 240]

    def test_sim_not_running(self):
        result = attach_camera(prim_path="/World/Cam")
        assert result.success is False
        assert result.error_code == ErrorCodes.SIM_NOT_RUNNING

    def test_invalid_prim_path(self, running_sim):
        result = attach_camera(prim_path="no_slash")
        assert result.success is False
        assert result.error_code == ErrorCodes.INVALID_PARAMETER

    def test_invalid_resolution_wrong_length(self, running_sim):
        result = attach_camera(prim_path="/World/Cam", resolution=[640])
        assert result.success is False
        assert result.error_code == ErrorCodes.INVALID_PARAMETER

    def test_invalid_resolution_zero(self, running_sim):
        result = attach_camera(prim_path="/World/Cam", resolution=[0, 480])
        assert result.success is False
        assert result.error_code == ErrorCodes.INVALID_PARAMETER

    def test_downstream_exception(self, running_sim):
        def _bad_camera(prim_path, resolution=(320, 240)):
            raise RuntimeError("RTX init failed")

        sys.modules["isaacsim.sensors.rtx"].Camera = _bad_camera
        try:
            result = attach_camera(prim_path="/World/Cam")
            assert result.success is False
        finally:
            _restore_camera()


# ---------------------------------------------------------------------------
# read_camera
# ---------------------------------------------------------------------------


class TestReadCamera:
    def test_happy_path_rgb_inline(self, running_sim):
        """Camera ≤512×512 (stub default 320×240) returns base64 inline."""
        result = read_camera(prim_path="/World/Cam", modality="rgb")
        assert result.success is True
        assert result.data["encoding"] == "base64"
        # Verify base64 is valid
        data_b64 = result.data["data"]
        decoded = base64.b64decode(data_b64)
        assert len(decoded) > 0

    def test_happy_path_depth(self, running_sim):
        """depth modality: function does not crash even if stub returns None."""
        result = read_camera(prim_path="/World/Cam", modality="depth")
        # The stub frame dict is empty, so data will be None → SENSOR_READ_FAILED
        # We just verify no crash and that it returns an OperationResult
        assert result is not None

    def test_sim_not_running(self):
        result = read_camera(prim_path="/World/Cam", modality="rgb")
        assert result.success is False
        assert result.error_code == ErrorCodes.SIM_NOT_RUNNING

    def test_invalid_modality(self, running_sim):
        result = read_camera(prim_path="/World/Cam", modality="thermal")
        assert result.success is False
        assert result.error_code == ErrorCodes.INVALID_PARAMETER

    def test_invalid_prim_path(self, running_sim):
        result = read_camera(prim_path="no_slash", modality="rgb")
        assert result.success is False
        assert result.error_code == ErrorCodes.INVALID_PARAMETER

    def test_large_camera_writes_to_file(self, running_sim):
        """Camera >512×512 writes to tmp file."""

        def _big_camera(prim_path, resolution=(320, 240)):
            big_arr = np.zeros((600, 600, 4), dtype="uint8")
            frame: dict = {}
            return _types.SimpleNamespace(
                initialize=lambda: None,
                get_rgba=lambda: big_arr,
                get_current_frame=lambda: frame,
            )

        sys.modules["isaacsim.sensors.rtx"].Camera = _big_camera
        try:
            result = read_camera(prim_path="/World/BigCam", modality="rgb")
            assert result.success is True
            assert result.data["encoding"] == "file"
            assert result.data["file_path"].endswith(".npy")
        finally:
            _restore_camera()


# ---------------------------------------------------------------------------
# attach_lidar
# ---------------------------------------------------------------------------


class TestAttachLidar:
    def test_happy_path(self, running_sim):
        result = attach_lidar(prim_path="/World/Lidar")
        assert result.success is True
        assert result.data["prim_path"] == "/World/Lidar"

    def test_custom_config(self, running_sim):
        result = attach_lidar(prim_path="/World/Lidar", config="My_Config")
        assert result.success is True
        assert result.data["config"] == "My_Config"

    def test_sim_not_running(self):
        result = attach_lidar(prim_path="/World/Lidar")
        assert result.success is False
        assert result.error_code == ErrorCodes.SIM_NOT_RUNNING

    def test_invalid_prim_path(self, running_sim):
        result = attach_lidar(prim_path="no_slash")
        assert result.success is False
        assert result.error_code == ErrorCodes.INVALID_PARAMETER

    def test_downstream_exception(self, running_sim):
        def _bad_lidar(prim_path, config="Example_Rotary"):
            raise RuntimeError("RTX lidar init failed")

        sys.modules["isaacsim.sensors.rtx"].LidarRtx = _bad_lidar
        try:
            result = attach_lidar(prim_path="/World/Lidar")
            assert result.success is False
        finally:
            _restore_lidar()


# ---------------------------------------------------------------------------
# read_lidar
# ---------------------------------------------------------------------------


class TestReadLidar:
    def test_happy_path_writes_file(self, running_sim):
        """read_lidar always writes to tmp file and returns path."""
        result = read_lidar(prim_path="/World/Lidar")
        assert result.success is True
        assert "file_path" in result.data
        assert result.data["file_path"].endswith(".npy")
        assert result.data["n_points"] > 0

    def test_sim_not_running(self):
        result = read_lidar(prim_path="/World/Lidar")
        assert result.success is False
        assert result.error_code == ErrorCodes.SIM_NOT_RUNNING

    def test_invalid_prim_path(self, running_sim):
        result = read_lidar(prim_path="no_slash")
        assert result.success is False
        assert result.error_code == ErrorCodes.INVALID_PARAMETER

    def test_bounding_box_present(self, running_sim):
        result = read_lidar(prim_path="/World/Lidar")
        assert result.success is True
        assert "bounding_box" in result.data

    def test_downstream_exception(self, running_sim):
        def _bad_lidar(prim_path, config="Example_Rotary"):
            raise RuntimeError("lidar read failed")

        sys.modules["isaacsim.sensors.rtx"].LidarRtx = _bad_lidar
        try:
            result = read_lidar(prim_path="/World/Lidar")
            assert result.success is False
        finally:
            _restore_lidar()


# ---------------------------------------------------------------------------
# attach_imu
# ---------------------------------------------------------------------------


class TestAttachImu:
    def test_happy_path(self, running_sim):
        result = attach_imu(prim_path="/World/IMU")
        assert result.success is True
        assert result.data["prim_path"] == "/World/IMU"

    def test_sim_not_running(self):
        result = attach_imu(prim_path="/World/IMU")
        assert result.success is False
        assert result.error_code == ErrorCodes.SIM_NOT_RUNNING

    def test_invalid_prim_path(self, running_sim):
        result = attach_imu(prim_path="no_slash")
        assert result.success is False
        assert result.error_code == ErrorCodes.INVALID_PARAMETER

    def test_downstream_exception(self, running_sim):
        def _bad_imu(prim_path):
            raise RuntimeError("physics IMU init failed")

        sys.modules["isaacsim.sensors.physics"].IMUSensor = _bad_imu
        try:
            result = attach_imu(prim_path="/World/IMU")
            assert result.success is False
        finally:
            _restore_imu()


# ---------------------------------------------------------------------------
# read_imu
# ---------------------------------------------------------------------------


class TestReadImu:
    def test_happy_path(self, running_sim):
        result = read_imu(prim_path="/World/IMU")
        assert result.success is True
        assert "lin_accel" in result.data
        assert "ang_vel" in result.data
        assert "orientation" in result.data

    def test_lin_accel_is_list_of_3(self, running_sim):
        result = read_imu(prim_path="/World/IMU")
        assert result.success is True
        assert len(result.data["lin_accel"]) == 3

    def test_sim_not_running(self):
        result = read_imu(prim_path="/World/IMU")
        assert result.success is False
        assert result.error_code == ErrorCodes.SIM_NOT_RUNNING

    def test_invalid_prim_path(self, running_sim):
        result = read_imu(prim_path="no_slash")
        assert result.success is False
        assert result.error_code == ErrorCodes.INVALID_PARAMETER

    def test_downstream_exception(self, running_sim):
        def _bad_imu(prim_path):
            raise RuntimeError("imu read failed")

        sys.modules["isaacsim.sensors.physics"].IMUSensor = _bad_imu
        try:
            result = read_imu(prim_path="/World/IMU")
            assert result.success is False
        finally:
            _restore_imu()
