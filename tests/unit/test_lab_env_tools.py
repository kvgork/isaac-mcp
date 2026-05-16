"""
Unit tests for tools/lab_env_tools.py

Tests per tool:
- list_tasks: happy path, LAB_IMPORT_FAILED
- task_info: happy path, invalid task name, TASK_NOT_FOUND
- instantiate_env: happy path, invalid task, invalid device, runtime lock conflict
- env_step: happy path, no env open
- env_reset: happy path, no env open
- env_close: happy path, no env open (noop)
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from isaac_mcp.utils.exceptions import IsaacMCPError
from isaac_mcp.utils.operation_result import ErrorCodes


@pytest.fixture(autouse=True)
def reset_runtime():
    """Reset module-level _runtime singleton between tests."""
    import isaac_mcp.tools.lab_env_tools as m

    m._runtime = None
    yield
    m._runtime = None


@pytest.fixture(autouse=True)
def reset_lock():
    """Reset the module-level RuntimeLock singleton between tests (H1 fix)."""
    from isaac_mcp.bridge.runtime_lock import reset_runtime_lock_for_testing

    reset_runtime_lock_for_testing()
    yield
    reset_runtime_lock_for_testing()


@pytest.fixture()
def mock_lock_free():
    """RuntimeLock singleton that reports no current owner (free) and always acquires."""
    lock = MagicMock()
    lock.current_owner.return_value = None
    lock.acquire.return_value = True
    with patch("isaac_mcp.tools.lab_env_tools.get_runtime_lock", return_value=lock):
        yield lock


@pytest.fixture()
def mock_runtime():
    runtime = MagicMock()
    with patch("isaac_mcp.tools.lab_env_tools._get_runtime", return_value=runtime):
        yield runtime


class TestListTasks:
    def test_happy_path(self, mock_runtime):
        mock_runtime.list_tasks.return_value = ["Isaac-Cartpole-v0", "Isaac-Ant-v1"]

        from isaac_mcp.tools.lab_env_tools import list_tasks

        result = list_tasks(filter="")
        assert result.success is True
        assert result.data["count"] == 2
        assert "Isaac-Cartpole-v0" in result.data["tasks"]

    def test_with_filter(self, mock_runtime):
        mock_runtime.list_tasks.return_value = ["Isaac-Cartpole-v0"]

        from isaac_mcp.tools.lab_env_tools import list_tasks

        result = list_tasks(filter="Cartpole")
        assert result.success is True

    def test_lab_import_failed(self, mock_runtime):
        mock_runtime.list_tasks.side_effect = IsaacMCPError(
            "no gymnasium", error_code=ErrorCodes.LAB_IMPORT_FAILED
        )

        from isaac_mcp.tools.lab_env_tools import list_tasks

        result = list_tasks()
        assert result.success is False
        assert result.error_code == ErrorCodes.LAB_IMPORT_FAILED

    def test_unexpected_error(self, mock_runtime):
        mock_runtime.list_tasks.side_effect = RuntimeError("boom")

        from isaac_mcp.tools.lab_env_tools import list_tasks

        result = list_tasks()
        assert result.success is False
        assert result.error_code == ErrorCodes.UNKNOWN_ERROR


class TestTaskInfo:
    def test_happy_path(self, mock_runtime):
        mock_runtime.get_task_info.return_value = {
            "task": "Isaac-Cartpole-v0",
            "observation_space": "Box(4,)",
            "action_space": "Discrete(2)",
        }

        from isaac_mcp.tools.lab_env_tools import task_info

        result = task_info("Isaac-Cartpole-v0")
        assert result.success is True
        assert result.data["task"] == "Isaac-Cartpole-v0"

    def test_invalid_task_name(self, mock_runtime):
        from isaac_mcp.tools.lab_env_tools import task_info

        result = task_info("not a valid task name!!")
        assert result.success is False
        assert result.error_code == ErrorCodes.INVALID_PARAMETER

    def test_task_not_found(self, mock_runtime):
        mock_runtime.get_task_info.side_effect = IsaacMCPError(
            "not found", error_code=ErrorCodes.TASK_NOT_FOUND
        )

        from isaac_mcp.tools.lab_env_tools import task_info

        result = task_info("Isaac-Cartpole-v0")
        assert result.success is False
        assert result.error_code == ErrorCodes.TASK_NOT_FOUND


class TestInstantiateEnv:
    def test_happy_path(self, mock_runtime, mock_lock_free):
        from isaac_mcp.tools.lab_env_tools import instantiate_env

        result = instantiate_env("Isaac-Cartpole-v0", num_envs=4, device="cuda:0")
        assert result.success is True
        mock_runtime.instantiate.assert_called_once_with(
            "Isaac-Cartpole-v0", num_envs=4, device="cuda:0"
        )

    def test_invalid_task_name(self, mock_runtime, mock_lock_free):
        from isaac_mcp.tools.lab_env_tools import instantiate_env

        result = instantiate_env("bad task name!!", num_envs=4, device="cuda:0")
        assert result.success is False
        assert result.error_code == ErrorCodes.INVALID_PARAMETER

    def test_invalid_device(self, mock_runtime, mock_lock_free):
        from isaac_mcp.tools.lab_env_tools import instantiate_env

        result = instantiate_env("Isaac-Cartpole-v0", num_envs=4, device="gpu:0")
        assert result.success is False
        assert result.error_code == ErrorCodes.INVALID_PARAMETER

    def test_invalid_num_envs(self, mock_runtime, mock_lock_free):
        from isaac_mcp.tools.lab_env_tools import instantiate_env

        result = instantiate_env("Isaac-Cartpole-v0", num_envs=0, device="cuda:0")
        assert result.success is False
        assert result.error_code == ErrorCodes.INVALID_PARAMETER

    def test_runtime_lock_conflict_train_subprocess(self, mock_runtime):
        lock = MagicMock()
        lock.current_owner.return_value = "train_subprocess:12345"

        with patch("isaac_mcp.tools.lab_env_tools.get_runtime_lock", return_value=lock):
            from isaac_mcp.tools.lab_env_tools import instantiate_env

            result = instantiate_env("Isaac-Cartpole-v0")

        assert result.success is False
        assert result.error_code == ErrorCodes.RUNTIME_LOCKED

    def test_runtime_lock_cannot_acquire(self, mock_runtime):
        lock = MagicMock()
        lock.current_owner.return_value = None
        lock.acquire.return_value = False
        lock.current_owner.side_effect = [None, "in_process"]  # free then locked

        with patch("isaac_mcp.tools.lab_env_tools.get_runtime_lock", return_value=lock):
            from isaac_mcp.tools.lab_env_tools import instantiate_env

            result = instantiate_env("Isaac-Cartpole-v0")

        # acquire returns False → error
        assert result.success is False
        assert result.error_code == ErrorCodes.RUNTIME_LOCKED

    def test_env_instantiate_failed(self, mock_runtime, mock_lock_free):
        mock_runtime.instantiate.side_effect = IsaacMCPError(
            "failed", error_code=ErrorCodes.ENV_INSTANTIATE_FAILED
        )

        from isaac_mcp.tools.lab_env_tools import instantiate_env

        result = instantiate_env("Isaac-Cartpole-v0")
        assert result.success is False
        assert result.error_code == ErrorCodes.ENV_INSTANTIATE_FAILED


class TestEnvStep:
    def test_happy_path(self, mock_runtime):
        mock_runtime.step.return_value = {"obs": [0.1, 0.2], "reward": [1.0], "done": [False]}

        from isaac_mcp.tools.lab_env_tools import env_step

        result = env_step([[0.0, 1.0]])
        assert result.success is True
        assert "obs" in result.data

    def test_no_env_open(self, mock_runtime):
        mock_runtime.step.side_effect = IsaacMCPError(
            "no env", error_code=ErrorCodes.ENV_INSTANTIATE_FAILED
        )

        from isaac_mcp.tools.lab_env_tools import env_step

        result = env_step([[0.0]])
        assert result.success is False
        assert result.error_code == ErrorCodes.ENV_INSTANTIATE_FAILED

    def test_unexpected_error(self, mock_runtime):
        mock_runtime.step.side_effect = RuntimeError("crash")

        from isaac_mcp.tools.lab_env_tools import env_step

        result = env_step([[0.0]])
        assert result.success is False
        assert result.error_code == ErrorCodes.UNKNOWN_ERROR


class TestEnvReset:
    def test_happy_path(self, mock_runtime):
        mock_runtime.reset.return_value = {"obs": [0.0, 0.1]}

        from isaac_mcp.tools.lab_env_tools import env_reset

        result = env_reset()
        assert result.success is True
        assert "obs" in result.data

    def test_no_env_open(self, mock_runtime):
        mock_runtime.reset.side_effect = IsaacMCPError(
            "no env", error_code=ErrorCodes.ENV_INSTANTIATE_FAILED
        )

        from isaac_mcp.tools.lab_env_tools import env_reset

        result = env_reset()
        assert result.success is False

    def test_unexpected_error(self, mock_runtime):
        mock_runtime.reset.side_effect = RuntimeError("crash")

        from isaac_mcp.tools.lab_env_tools import env_reset

        result = env_reset()
        assert result.success is False
        assert result.error_code == ErrorCodes.UNKNOWN_ERROR


class TestEnvClose:
    def test_happy_path(self):
        import isaac_mcp.tools.lab_env_tools as m

        mock_runtime_obj = MagicMock()
        m._runtime = mock_runtime_obj

        lock = MagicMock()
        lock.current_owner.return_value = "in_process"

        with patch("isaac_mcp.tools.lab_env_tools.get_runtime_lock", return_value=lock):
            from isaac_mcp.tools.lab_env_tools import env_close

            result = env_close()

        assert result.success is True
        mock_runtime_obj.close.assert_called_once()
        assert m._runtime is None
        lock.release.assert_called_once_with("in_process")

    def test_no_env_open_is_success(self):
        import isaac_mcp.tools.lab_env_tools as m

        m._runtime = None

        from isaac_mcp.tools.lab_env_tools import env_close

        result = env_close()
        assert result.success is True
        assert "No environment" in result.data["message"]

    def test_unexpected_error(self):
        import isaac_mcp.tools.lab_env_tools as m

        mock_runtime_obj = MagicMock()
        mock_runtime_obj.close.side_effect = RuntimeError("crash")
        m._runtime = mock_runtime_obj

        lock = MagicMock()
        lock.current_owner.return_value = None

        with patch("isaac_mcp.tools.lab_env_tools.get_runtime_lock", return_value=lock):
            from isaac_mcp.tools.lab_env_tools import env_close

            result = env_close()

        assert result.success is False
        assert result.error_code == ErrorCodes.UNKNOWN_ERROR
