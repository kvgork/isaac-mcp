"""
Unit tests for bridge/lab_runtime.py

Tests:
- list_tasks: mock gymnasium.envs.registry, filter behaviour
- list_tasks: LAB_IMPORT_FAILED when gymnasium not importable
- list_tasks: fallback registry path (gymnasium.envs.registration.registry)
- list_tasks: graceful empty list when no registry attribute at all
- get_task_info: happy path + TASK_NOT_FOUND + ENV_INSTANTIATE_FAILED
- instantiate: mock gymnasium.make
- step/reset: env delegate calls
- close: sets env_handle to None
- _sanitise_tensor: truncation, tolist path, iterator path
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

    def test_list_tasks_fallback_to_registration_registry(self):
        """When envs.registry raises AttributeError, falls back to envs.registration.registry."""
        from isaac_mcp.bridge.lab_runtime import LabRuntime

        mock_gym = MagicMock(spec=[])
        # No 'envs' attribute at all on the top-level mock — but we need envs
        mock_gym.envs = MagicMock(spec=[])  # no .registry attribute
        mock_gym.envs.registration = MagicMock()
        mock_gym.envs.registration.registry = {"Isaac-Fallback-v0": object()}

        with patch("isaac_mcp.bridge.lab_runtime._require_gymnasium", return_value=mock_gym):
            runtime = LabRuntime()
            tasks = runtime.list_tasks()

        assert "Isaac-Fallback-v0" in tasks

    def test_list_tasks_no_registry_returns_empty(self):
        """When neither registry attribute exists, returns empty list."""
        from isaac_mcp.bridge.lab_runtime import LabRuntime

        mock_gym = MagicMock(spec=[])
        mock_gym.envs = MagicMock(spec=[])
        # Neither .registry nor .registration — should return []

        with patch("isaac_mcp.bridge.lab_runtime._require_gymnasium", return_value=mock_gym):
            runtime = LabRuntime()
            tasks = runtime.list_tasks()

        assert tasks == []


class TestGetTaskInfo:
    def test_happy_path(self):
        """get_task_info returns observation_space and action_space."""
        from isaac_mcp.bridge.lab_runtime import LabRuntime

        mock_env = MagicMock()
        mock_env.observation_space = "Box(8,)"
        mock_env.action_space = "Box(2,)"
        mock_env.max_episode_length = 1000

        mock_gym = MagicMock()
        mock_gym.make.return_value = mock_env

        with patch("isaac_mcp.bridge.lab_runtime._require_gymnasium", return_value=mock_gym):
            runtime = LabRuntime()
            info = runtime.get_task_info("Isaac-Cartpole-v0")

        assert info["observation_space"] == "Box(8,)"
        assert info["action_space"] == "Box(2,)"
        assert info["max_episode_length"] == 1000
        mock_env.close.assert_called_once()

    def test_task_not_found(self):
        """get_task_info raises TASK_NOT_FOUND when task not in registry."""
        from isaac_mcp.bridge.lab_runtime import LabRuntime

        mock_gym = MagicMock()
        mock_gym.make.side_effect = Exception("Isaac-Missing-v0 not found in registry")

        with patch("isaac_mcp.bridge.lab_runtime._require_gymnasium", return_value=mock_gym):
            runtime = LabRuntime()
            with pytest.raises(IsaacMCPError) as exc_info:
                runtime.get_task_info("Isaac-Missing-v0")

        assert exc_info.value.error_code == ErrorCodes.TASK_NOT_FOUND

    def test_env_instantiate_failed_non_not_found(self):
        """get_task_info raises ENV_INSTANTIATE_FAILED on non-'not found' RuntimeError."""
        from isaac_mcp.bridge.lab_runtime import LabRuntime

        mock_gym = MagicMock()
        mock_gym.make.side_effect = RuntimeError("CUDA out of memory")

        with patch("isaac_mcp.bridge.lab_runtime._require_gymnasium", return_value=mock_gym):
            runtime = LabRuntime()
            with pytest.raises(IsaacMCPError) as exc_info:
                runtime.get_task_info("Isaac-Cartpole-v0")

        assert exc_info.value.error_code == ErrorCodes.ENV_INSTANTIATE_FAILED

    def test_env_closed_even_on_attribute_error(self):
        """close() is always called even if reading spaces raises."""
        from isaac_mcp.bridge.lab_runtime import LabRuntime

        mock_env = MagicMock()
        type(mock_env).observation_space = property(
            lambda self: (_ for _ in ()).throw(RuntimeError("space error"))
        )

        mock_gym = MagicMock()
        mock_gym.make.return_value = mock_env

        with patch("isaac_mcp.bridge.lab_runtime._require_gymnasium", return_value=mock_gym):
            runtime = LabRuntime()
            with pytest.raises(RuntimeError):
                runtime.get_task_info("Isaac-Cartpole-v0")

        mock_env.close.assert_called_once()

    def test_max_episode_length_from_unwrapped(self):
        """Falls back to env.unwrapped.max_episode_length."""
        from isaac_mcp.bridge.lab_runtime import LabRuntime

        mock_env = MagicMock(spec=["observation_space", "action_space", "unwrapped", "close"])
        mock_env.observation_space = "Box(4,)"
        mock_env.action_space = "Box(1,)"
        mock_env.unwrapped = MagicMock()
        mock_env.unwrapped.max_episode_length = 500

        mock_gym = MagicMock()
        mock_gym.make.return_value = mock_env

        with patch("isaac_mcp.bridge.lab_runtime._require_gymnasium", return_value=mock_gym):
            runtime = LabRuntime()
            info = runtime.get_task_info("Isaac-Cartpole-v0")

        assert info["max_episode_length"] == 500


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

    def test_step_raises_on_env_failure(self):
        """Env step exception wrapped in IsaacMCPError."""
        from isaac_mcp.bridge.lab_runtime import LabRuntime

        mock_env = MagicMock()
        mock_env.step.side_effect = RuntimeError("step crashed")

        runtime = LabRuntime()
        runtime._env = mock_env
        with pytest.raises(IsaacMCPError) as exc_info:
            runtime.step([[0.0]])
        assert exc_info.value.error_code == ErrorCodes.ENV_INSTANTIATE_FAILED

    def test_step_non_tuple_result(self):
        """Handle env.step returning non-tuple result."""
        from isaac_mcp.bridge.lab_runtime import LabRuntime

        mock_env = MagicMock()
        mock_env.step.return_value = [0.1, 0.2, 0.3]  # not a tuple

        runtime = LabRuntime()
        runtime._env = mock_env
        result = runtime.step([[0.0]])
        assert "obs" in result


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

    def test_reset_raises_on_env_failure(self):
        """Env reset exception wrapped in IsaacMCPError."""
        from isaac_mcp.bridge.lab_runtime import LabRuntime

        mock_env = MagicMock()
        mock_env.reset.side_effect = RuntimeError("reset crashed")

        runtime = LabRuntime()
        runtime._env = mock_env
        with pytest.raises(IsaacMCPError) as exc_info:
            runtime.reset()
        assert exc_info.value.error_code == ErrorCodes.ENV_INSTANTIATE_FAILED

    def test_reset_non_tuple_result(self):
        """Handle env.reset returning non-tuple result."""
        from isaac_mcp.bridge.lab_runtime import LabRuntime

        mock_env = MagicMock()
        mock_env.reset.return_value = [1.0, 2.0, 3.0]  # not a tuple

        runtime = LabRuntime()
        runtime._env = mock_env
        result = runtime.reset()
        assert "obs" in result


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

    def test_close_handles_exception_in_env_close(self):
        """Exception in env.close() is logged but not re-raised."""
        from isaac_mcp.bridge.lab_runtime import LabRuntime

        mock_env = MagicMock()
        mock_env.close.side_effect = RuntimeError("close failed")

        runtime = LabRuntime()
        runtime._env = mock_env

        # Should not raise
        runtime.close()
        assert runtime.env_handle is None


class TestSanitiseTensor:
    def test_tolist_path(self):
        """Objects with .tolist() method are handled."""
        from isaac_mcp.bridge.lab_runtime import _sanitise_tensor

        class FakeTensor:
            def tolist(self):
                return [1.0, 2.0, 3.0]

            def flatten(self):
                return self

        result = _sanitise_tensor(FakeTensor(), "obs")
        assert result["obs"] == [1.0, 2.0, 3.0]

    def test_iterable_path(self):
        from isaac_mcp.bridge.lab_runtime import _sanitise_tensor

        result = _sanitise_tensor([4, 5, 6], "reward")
        assert result["reward"] == [4, 5, 6]

    def test_scalar_path(self):
        from isaac_mcp.bridge.lab_runtime import _sanitise_tensor

        result = _sanitise_tensor(42.0, "done")
        assert result["done"] == [42.0]

    def test_truncation_sets_flag(self):
        from isaac_mcp.bridge.lab_runtime import _sanitise_tensor

        big = list(range(2000))
        result = _sanitise_tensor(big, "obs")
        assert len(result["obs"]) == 1024
        assert result["_truncated"] is True
