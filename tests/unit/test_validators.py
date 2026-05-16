"""
Unit tests for validators.py.

Each validator has at least one positive (happy path) test and one negative test
that asserts IsaacMCPError with error_code=INVALID_PARAMETER is raised.
"""

import math

import pytest

from isaac_mcp.utils.exceptions import IsaacMCPError
from isaac_mcp.utils.operation_result import ErrorCodes
from isaac_mcp.utils.validators import (
    validate_positive,
    validate_prim_path,
    validate_quat_xyzw,
    validate_task_name,
    validate_timeout,
    validate_usd_path,
    validate_vec3,
)


class TestValidatePositive:
    def test_valid_positive_value(self):
        assert validate_positive(1.0, "dt") == 1.0

    def test_valid_small_positive_value(self):
        assert validate_positive(1e-6, "scale") == 1e-6

    def test_zero_raises(self):
        with pytest.raises(IsaacMCPError) as exc_info:
            validate_positive(0.0, "dt")
        assert exc_info.value.error_code == ErrorCodes.INVALID_PARAMETER
        assert "dt" in exc_info.value.message

    def test_negative_raises(self):
        with pytest.raises(IsaacMCPError) as exc_info:
            validate_positive(-5.0, "scale")
        assert exc_info.value.error_code == ErrorCodes.INVALID_PARAMETER


class TestValidateTimeout:
    def test_valid_timeout(self):
        assert validate_timeout(30.0) == 30.0

    def test_valid_timeout_at_max(self):
        assert validate_timeout(300.0) == 300.0

    def test_zero_raises(self):
        with pytest.raises(IsaacMCPError) as exc_info:
            validate_timeout(0.0)
        assert exc_info.value.error_code == ErrorCodes.INVALID_PARAMETER

    def test_exceeds_max_raises(self):
        with pytest.raises(IsaacMCPError) as exc_info:
            validate_timeout(301.0)
        assert exc_info.value.error_code == ErrorCodes.INVALID_PARAMETER

    def test_custom_max(self):
        assert validate_timeout(60.0, max_value=120.0) == 60.0

    def test_custom_max_exceeded_raises(self):
        with pytest.raises(IsaacMCPError):
            validate_timeout(121.0, max_value=120.0)


class TestValidatePrimPath:
    def test_valid_world_path(self):
        assert validate_prim_path("/World/Robot") == "/World/Robot"

    def test_valid_nested_path(self):
        assert validate_prim_path("/World/Scene/Robots/Bot0") == "/World/Scene/Robots/Bot0"

    def test_empty_raises(self):
        with pytest.raises(IsaacMCPError) as exc_info:
            validate_prim_path("")
        assert exc_info.value.error_code == ErrorCodes.INVALID_PARAMETER

    def test_no_leading_slash_raises(self):
        with pytest.raises(IsaacMCPError) as exc_info:
            validate_prim_path("World/Robot")
        assert exc_info.value.error_code == ErrorCodes.INVALID_PARAMETER

    def test_parent_reference_raises(self):
        with pytest.raises(IsaacMCPError) as exc_info:
            validate_prim_path("/World/../etc")
        assert exc_info.value.error_code == ErrorCodes.INVALID_PARAMETER

    def test_space_in_path_raises(self):
        with pytest.raises(IsaacMCPError) as exc_info:
            validate_prim_path("/World/My Robot")
        assert exc_info.value.error_code == ErrorCodes.INVALID_PARAMETER


class TestValidateUsdPath:
    def test_valid_absolute_path(self):
        assert validate_usd_path("/home/user/assets/robot.usd") == "/home/user/assets/robot.usd"

    def test_valid_omniverse_url(self):
        url = "omniverse://localhost/NVIDIA/Assets/robot.usd"
        assert validate_usd_path(url) == url

    def test_empty_raises(self):
        with pytest.raises(IsaacMCPError) as exc_info:
            validate_usd_path("")
        assert exc_info.value.error_code == ErrorCodes.INVALID_PARAMETER

    def test_relative_path_raises(self):
        with pytest.raises(IsaacMCPError) as exc_info:
            validate_usd_path("assets/robot.usd")
        assert exc_info.value.error_code == ErrorCodes.INVALID_PARAMETER

    def test_http_url_raises(self):
        with pytest.raises(IsaacMCPError) as exc_info:
            validate_usd_path("http://example.com/robot.usd")
        assert exc_info.value.error_code == ErrorCodes.INVALID_PARAMETER


class TestValidateQuatXYZW:
    def test_identity_quaternion(self):
        result = validate_quat_xyzw([0.0, 0.0, 0.0, 1.0])
        assert result == (0.0, 0.0, 0.0, 1.0)

    def test_valid_normalised_quaternion(self):
        v = 1.0 / math.sqrt(2)
        result = validate_quat_xyzw([0.0, 0.0, v, v])
        assert abs(result[2] - v) < 1e-9

    def test_wrong_length_raises(self):
        with pytest.raises(IsaacMCPError) as exc_info:
            validate_quat_xyzw([0.0, 0.0, 1.0])
        assert exc_info.value.error_code == ErrorCodes.INVALID_PARAMETER

    def test_not_normalised_raises(self):
        with pytest.raises(IsaacMCPError) as exc_info:
            validate_quat_xyzw([1.0, 1.0, 1.0, 1.0])  # norm = 2
        assert exc_info.value.error_code == ErrorCodes.INVALID_PARAMETER

    def test_zero_quaternion_raises(self):
        with pytest.raises(IsaacMCPError):
            validate_quat_xyzw([0.0, 0.0, 0.0, 0.0])


class TestValidateVec3:
    def test_valid_origin(self):
        assert validate_vec3([0.0, 0.0, 0.0], "position") == (0.0, 0.0, 0.0)

    def test_valid_position(self):
        assert validate_vec3([1.0, -2.5, 3.14], "pos") == (1.0, -2.5, 3.14)

    def test_wrong_length_raises(self):
        with pytest.raises(IsaacMCPError) as exc_info:
            validate_vec3([1.0, 2.0], "position")
        assert exc_info.value.error_code == ErrorCodes.INVALID_PARAMETER
        assert "position" in exc_info.value.message

    def test_too_long_raises(self):
        with pytest.raises(IsaacMCPError):
            validate_vec3([1.0, 2.0, 3.0, 4.0], "scale")


class TestValidateTaskName:
    def test_valid_cartpole_task(self):
        assert validate_task_name("Isaac-Cartpole-v0") == "Isaac-Cartpole-v0"

    def test_valid_ant_task(self):
        assert validate_task_name("Isaac-Ant-Direct-v1") == "Isaac-Ant-Direct-v1"

    def test_empty_raises(self):
        with pytest.raises(IsaacMCPError) as exc_info:
            validate_task_name("")
        assert exc_info.value.error_code == ErrorCodes.INVALID_PARAMETER

    def test_no_version_suffix_raises(self):
        with pytest.raises(IsaacMCPError) as exc_info:
            validate_task_name("Isaac-Cartpole")
        assert exc_info.value.error_code == ErrorCodes.INVALID_PARAMETER

    def test_spaces_raise(self):
        with pytest.raises(IsaacMCPError):
            validate_task_name("Isaac Cartpole v0")

    def test_wrong_version_format_raises(self):
        with pytest.raises(IsaacMCPError):
            validate_task_name("Isaac-Cartpole-version0")


class TestValidateSafeFilePath:
    """Tests for validate_safe_file_path — M3 fix: train_log_root included in allowlist."""

    def test_home_path_accepted(self, tmp_path):
        import os

        from isaac_mcp.utils.validators import validate_safe_file_path

        home = os.path.expanduser("~")
        path = home + "/some/checkpoint.pt"
        assert validate_safe_file_path(path, "checkpoint") == path

    def test_tmp_path_accepted(self):
        from isaac_mcp.utils.validators import validate_safe_file_path

        assert validate_safe_file_path("/tmp/myfile.usd", "urdf_path") == "/tmp/myfile.usd"

    def test_traversal_rejected(self):
        from isaac_mcp.utils.validators import validate_safe_file_path

        with pytest.raises(IsaacMCPError) as exc_info:
            validate_safe_file_path("/tmp/../etc/passwd", "path")
        assert exc_info.value.error_code == ErrorCodes.INVALID_PARAMETER

    def test_relative_path_rejected(self):
        from isaac_mcp.utils.validators import validate_safe_file_path

        with pytest.raises(IsaacMCPError) as exc_info:
            validate_safe_file_path("relative/path.pt", "checkpoint")
        assert exc_info.value.error_code == ErrorCodes.INVALID_PARAMETER

    def test_train_log_root_prefix_accepted(self, monkeypatch, tmp_path):
        """M3 fix: paths under train_log_root should pass validation."""

        from isaac_mcp.utils.validators import validate_safe_file_path

        # Set ISAAC_MCP_TRAIN_LOG_ROOT to a tmp path outside $HOME
        custom_log_root = str(tmp_path / "custom-logs")
        monkeypatch.setenv("ISAAC_MCP_TRAIN_LOG_ROOT", custom_log_root)

        # Path under the custom log root should be accepted
        checkpoint_path = custom_log_root + "/job-abc/model.pt"
        result = validate_safe_file_path(checkpoint_path, "checkpoint")
        assert result == checkpoint_path
