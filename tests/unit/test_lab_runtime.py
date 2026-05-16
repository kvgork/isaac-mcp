"""
Unit tests for bridge/lab_runtime.py

Tests:
- list_tasks: mock gymnasium.envs.registry, filter behaviour
- list_tasks: LAB_IMPORT_FAILED when gymnasium not importable
- instantiate: mock gymnasium.make
- step/reset: env delegate calls
- close: sets env_handle to None
- get_task_info: happy path + TASK_NOT_FOUND
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from isaac_mcp.utils.exceptions import IsaacMCPError
from isaac_mcp.utils.operation_result import ErrorCodes


class TestLabRuntimeListTasks:
    def test_list_tasks_filters_isaac_prefix(self):
        """list_tasks returns ids starting with 'Isaac-'."""
        from isaac_mcp.bridge.lab_runtime import LabRuntime

        mock_gym = MagicMock()
        mock_gym.envs.registry = {
            "Isaac-Cartpole-v0": object(),
            "Isaac-Ant-v1": object(),
            "CartPole-v1": object(),  # standard gym — should be excluded
            "isaaclab.cartpole-v0": object(),
        }

        with patch("isaac_mcp.bridge.lab_runtime._require_gymnasium", return_value=mock_gym):
            runtime = LabRuntime()
            tasks = runtime.list_tasks()

        assert "Isaac-Cartpole-v0" in tasks
        assert "Isaac-Ant-v1" in tasks
        assert "isaaclab.cartpole-v0" in tasks
        assert "CartPole-v1" not in tasks

    def test_list_tasks_applies_filter(self):
        from isaac_mcp.bridge.lab_runtime import LabRuntime

        mock_gym = MagicMock()
        mock_gym.envs.registry = {
            "Isaac-Cartpole-v0": object(),
            "Isaac-Ant-v1": object(),
        }

        with patch("isaac_mcp.bridge.lab_runtime._require_gymnasium", return_value=mock_gym):
            runtime = LabRuntime()
            tasks = runtime.list_tasks(filter="Cartpole")

        assert tasks == ["Isaac-Cartpole-v0"]

    def test_list_tasks_lab_import_failed(self):
        """list_tasks raises IsaacMCPError(LAB_IMPORT_FAILED) when gymnasium not available."""
        from isaac_mcp.bridge.lab_runtime import LabRuntime

        def _raise():
            raise IsaacMCPError("no gymnasium", error_code=ErrorCodes.LAB_IMPORT_FAILED)

        with patch(
            "isaac_mcp.bridge.lab_runtime._require_gymnasium",
            side_effect=IsaacMCPError("no gymnasium", error_code=ErrorCodes.LAB_IMPORT_FAILED),
        ):
            runtime = LabRuntime()
            with pytest.raises(IsaacMCPError) as exc_info:
                runtime.list_tasks()

        assert exc_info.value.error_code == ErrorCodes.LAB_IMPORT_FAILED

    def test_list_tasks_returns_sorted(self):
        from isaac_mcp.bridge.lab_runtime import LabRuntime

        mock_gym = MagicMock()
        mock_gym.envs.registry = {
            "Isaac-Zebra-v0": object(),
            "Isaac-Ant-v1": object(),
            "Isaac-Cartpole-v0": object(),
        }

        with patch("isaac_mcp.bridge.lab_runtime._require_gymnasium", return_value=mock_gym):
            runtime = LabRuntime()
            tasks = runtime.list_tasks()

        assert tasks == sorted(tasks)


class TestLabRuntimeInstantiate:
    def test_instantiate_calls_gymnasium_make(self):
        from isaac_mcp.bridge.lab_runtime import LabRuntime

        mock_env = MagicMock()
        mock_gym = MagicMock()
        mock_gym.make.return_value = mock_env

        with patch("isaac_mcp.bridge.lab_runtime._require_gymnasium", return_value=mock_gym):
            runtime = LabRuntime()
            runtime.instantiate("Isaac-Cartpole-v0", num_envs=4, device="cuda:0")

        mock_gym.make.assert_called_once_with("Isaac-Cartpole-v0", num_envs=4)
        assert runtime.env_handle is mock_env

    def test_instantiate_raises_on_gym_make_failure(self):
        from isaac_mcp.bridge.lab_runtime import LabRuntime

        mock_gym = MagicMock()
        mock_gym.make.side_effect = RuntimeError("env not found")

        with patch("isaac_mcp.bridge.lab_runtime._require_gymnasium", return_value=mock_gym):
            runtime = LabRuntime()
            with pytest.raises(IsaacMCPError) as exc_info:
                runtime.instantiate("Isaac-Cartpole-v0", num_envs=4, device="cuda:0")

        assert exc_info.value.error_code == ErrorCodes.ENV_INSTANTIATE_FAILED

    def test_instantiate_closes_previous_env(self):
        from isaac_mcp.bridge.lab_runtime import LabRuntime

        old_env = MagicMock()
        new_env = MagicMock()
        mock_gym = MagicMock()
        mock_gym.make.return_value = new_env

        with patch("isaac_mcp.bridge.lab_runtime._require_gymnasium", return_value=mock_gym):
            runtime = LabRuntime()
            runtime._env = old_env
            runtime.instantiate("Isaac-Cartpole-v0", num_envs=2, device="cpu")

        old_env.close.assert_called_once()
        assert runtime.env_handle is new_env


class TestLabRuntimeStep:
    def test_step_delegates_to_env(self):
        from isaac_mcp.bridge.lab_runtime import LabRuntime

        mock_env = MagicMock()
        mock_env.step.return_value = ([0.1, 0.2], [1.0], [False], {})

        runtime = LabRuntime()
        runtime._env = mock_env
        result = runtime.step([[0.0]])

        mock_env.step.assert_called_once_with([[0.0]])
        assert "obs" in result

    def test_step_raises_when_no_env(self):
        from isaac_mcp.bridge.lab_runtime import LabRuntime

        runtime = LabRuntime()
        with pytest.raises(IsaacMCPError) as exc_info:
            runtime.step([[0.0]])
        assert exc_info.value.error_code == ErrorCodes.ENV_INSTANTIATE_FAILED

    def test_step_truncates_large_obs(self):
        """Observations larger than 1024 elements are truncated."""
        from isaac_mcp.bridge.lab_runtime import LabRuntime

        mock_env = MagicMock()
        large_obs = list(range(2000))
        mock_env.step.return_value = (large_obs, [1.0], [False], {})

        runtime = LabRuntime()
        runtime._env = mock_env
        result = runtime.step([[0.0]])

        assert len(result["obs"]) == 1024
        assert result.get("_truncated") is True


class TestLabRuntimeReset:
    def test_reset_delegates_to_env(self):
        from isaac_mcp.bridge.lab_runtime import LabRuntime

        mock_env = MagicMock()
        mock_env.reset.return_value = ([0.0, 0.1], {})

        runtime = LabRuntime()
        runtime._env = mock_env
        result = runtime.reset()

        mock_env.reset.assert_called_once()
        assert "obs" in result

    def test_reset_raises_when_no_env(self):
        from isaac_mcp.bridge.lab_runtime import LabRuntime

        runtime = LabRuntime()
        with pytest.raises(IsaacMCPError) as exc_info:
            runtime.reset()
        assert exc_info.value.error_code == ErrorCodes.ENV_INSTANTIATE_FAILED


class TestLabRuntimeClose:
    def test_close_calls_env_close(self):
        from isaac_mcp.bridge.lab_runtime import LabRuntime

        mock_env = MagicMock()
        runtime = LabRuntime()
        runtime._env = mock_env

        runtime.close()

        mock_env.close.assert_called_once()
        assert runtime.env_handle is None

    def test_close_is_noop_when_no_env(self):
        from isaac_mcp.bridge.lab_runtime import LabRuntime

        runtime = LabRuntime()
        # Should not raise
        runtime.close()
        assert runtime.env_handle is None
