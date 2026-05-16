"""
Isaac Lab runtime — gymnasium registry walker + ManagerBasedRLEnv factory.

All gymnasium / isaaclab imports are **lazy** (inside method bodies) to
honour the import-ordering constraint: SimulationApp must be constructed
before any isaaclab.* import.

On ImportError, raises IsaacMCPError(LAB_IMPORT_FAILED) with an
actionable suggestion to activate the lerobot-isaac-training pixi env.
"""

from __future__ import annotations

from typing import Any

from isaac_mcp.utils.exceptions import IsaacMCPError
from isaac_mcp.utils.logger import get_logger
from isaac_mcp.utils.operation_result import ErrorCodes

_logger = get_logger("bridge.lab_runtime")

# Maximum elements to return inline for obs/reward/done tensors
_MAX_ELEMENTS = 1024

_LAB_IMPORT_SUGGESTIONS = [
    "Activate ~/workspaces/lerobot-isaac-training pixi env first",
    "Ensure isaaclab installed via scripts/install_isaac_lab.sh",
    "Run: pixi shell -e full inside lerobot-isaac-training workspace",
]


def _require_gymnasium() -> Any:
    """Import and return the gymnasium module, raising LAB_IMPORT_FAILED on failure."""
    try:
        import gymnasium  # type: ignore[import]

        return gymnasium
    except ImportError as exc:
        raise IsaacMCPError(
            message=f"Cannot import gymnasium: {exc}",
            error_code=ErrorCodes.LAB_IMPORT_FAILED,
            suggestions=_LAB_IMPORT_SUGGESTIONS,
        ) from exc


def _sanitise_tensor(obj: Any, field_name: str) -> dict[str, Any]:
    """
    Convert a tensor/array/scalar to a JSON-serialisable dict.

    Caps at _MAX_ELEMENTS elements; sets _truncated=True if trimmed.
    """
    # Try to convert to a flat list
    try:
        # numpy or torch tensor
        if hasattr(obj, "tolist"):
            flat = obj.flatten().tolist() if hasattr(obj, "flatten") else list(obj.tolist())
        elif hasattr(obj, "__iter__"):
            flat = list(obj)
        else:
            flat = [obj]
    except Exception:
        flat = [str(obj)]

    truncated = False
    if len(flat) > _MAX_ELEMENTS:
        flat = flat[:_MAX_ELEMENTS]
        truncated = True

    result: dict[str, Any] = {field_name: flat}
    if truncated:
        result["_truncated"] = True
    return result


class LabRuntime:
    """
    Manages a single gymnasium / Isaac Lab environment handle.

    One LabRuntime instance is shared across all lab_env_tools calls.
    It stores the instantiated env in ``self._env``.
    """

    def __init__(self) -> None:
        self._env: Any = None

    # ------------------------------------------------------------------
    # Task listing
    # ------------------------------------------------------------------

    def list_tasks(self, filter: str = "") -> list[str]:
        """
        Return gymnasium task ids matching ``isaaclab.*`` or starting with
        ``"Isaac-"``, optionally filtered by a substring.

        Raises:
            IsaacMCPError(LAB_IMPORT_FAILED): If gymnasium is not importable.
        """
        gymnasium = _require_gymnasium()

        try:
            registry = gymnasium.envs.registry  # type: ignore[attr-defined]
        except AttributeError:
            # Older gymnasium API
            try:
                registry = gymnasium.envs.registration.registry  # type: ignore[attr-defined]
            except AttributeError:
                _logger.warning("Cannot access gymnasium registry; returning empty list")
                return []

        ids: list[str] = []
        for env_id in registry:
            env_id_str = str(env_id)
            if env_id_str.startswith("isaaclab.") or env_id_str.startswith("Isaac-"):
                ids.append(env_id_str)

        if filter:
            ids = [i for i in ids if filter.lower() in i.lower()]

        return sorted(ids)

    # ------------------------------------------------------------------
    # Task info (brief instantiation)
    # ------------------------------------------------------------------

    def get_task_info(self, task: str) -> dict[str, Any]:
        """
        Return observation/action space info for a task.

        Instantiates the env briefly (num_envs=1) then closes it.

        Raises:
            IsaacMCPError(LAB_IMPORT_FAILED): If gymnasium not importable.
            IsaacMCPError(TASK_NOT_FOUND): If task not in registry.
            IsaacMCPError(ENV_INSTANTIATE_FAILED): If env construction fails.
        """
        gymnasium = _require_gymnasium()

        try:
            env = gymnasium.make(task, num_envs=1)
        except Exception as exc:
            exc_str = str(exc)
            if "not found" in exc_str.lower() or "not registered" in exc_str.lower():
                raise IsaacMCPError(
                    message=f"Task '{task}' not found in gymnasium registry",
                    error_code=ErrorCodes.TASK_NOT_FOUND,
                    suggestions=[
                        "List available tasks with isaac_lab__list_tasks",
                        f"Ensure isaaclab is installed and '{task}' is registered",
                    ],
                ) from exc
            raise IsaacMCPError(
                message=f"Failed to instantiate env for task info: {exc}",
                error_code=ErrorCodes.ENV_INSTANTIATE_FAILED,
                suggestions=[
                    "Check that Isaac Sim is running (isaac_sim__start first)",
                    "Ensure the task package is installed",
                ],
            ) from exc

        try:
            obs_space = str(env.observation_space)
            act_space = str(env.action_space)
            info: dict[str, Any] = {
                "task": task,
                "observation_space": obs_space,
                "action_space": act_space,
            }
            # Try to extract episode length from cfg
            if hasattr(env, "max_episode_length"):
                info["max_episode_length"] = env.max_episode_length
            elif hasattr(env, "unwrapped") and hasattr(env.unwrapped, "max_episode_length"):
                info["max_episode_length"] = env.unwrapped.max_episode_length
        finally:
            try:
                env.close()
            except Exception:
                pass

        return info

    # ------------------------------------------------------------------
    # Env lifecycle
    # ------------------------------------------------------------------

    def instantiate(self, task: str, num_envs: int, device: str) -> None:
        """
        Create and store the gym environment.

        The env handle is accessible via ``env_handle``.

        Raises:
            IsaacMCPError(LAB_IMPORT_FAILED): gymnasium not available.
            IsaacMCPError(ENV_INSTANTIATE_FAILED): gym.make fails.
        """
        gymnasium = _require_gymnasium()

        if self._env is not None:
            _logger.warning("An env is already open; closing it before instantiating a new one")
            self.close()

        try:
            self._env = gymnasium.make(task, num_envs=num_envs)
        except Exception as exc:
            raise IsaacMCPError(
                message=f"Failed to instantiate env '{task}': {exc}",
                error_code=ErrorCodes.ENV_INSTANTIATE_FAILED,
                suggestions=[
                    "Check that Isaac Sim is running (isaac_sim__start first)",
                    f"Ensure task '{task}' is registered in gymnasium",
                    "Verify num_envs and device are valid",
                ],
            ) from exc

        _logger.info(f"Instantiated env {task}", num_envs=num_envs, device=device)

    def step(self, actions: list[list[float]]) -> dict[str, Any]:
        """
        Step the environment with the given actions.

        Returns a sanitised summary dict with obs, reward, done, info.

        Raises:
            IsaacMCPError(ENV_INSTANTIATE_FAILED): if no env is open.
        """
        if self._env is None:
            raise IsaacMCPError(
                message="No environment is instantiated — call isaac_lab__instantiate_env first",
                error_code=ErrorCodes.ENV_INSTANTIATE_FAILED,
                suggestions=["Call isaac_lab__instantiate_env to create an environment"],
            )

        try:
            result = self._env.step(actions)
        except Exception as exc:
            raise IsaacMCPError(
                message=f"Environment step failed: {exc}",
                error_code=ErrorCodes.ENV_INSTANTIATE_FAILED,
                suggestions=["Check actions shape matches env.action_space"],
            ) from exc

        # Unpack — gymnasium returns (obs, reward, terminated, truncated, info)
        # or (obs, reward, done, info) for older API
        if isinstance(result, tuple) and len(result) >= 4:
            obs = result[0]
            reward = result[1]
            done = result[2]
        else:
            obs, reward, done = result, None, None

        summary: dict[str, Any] = {}
        summary.update(_sanitise_tensor(obs, "obs"))
        if reward is not None:
            summary.update(_sanitise_tensor(reward, "reward"))
        if done is not None:
            summary.update(_sanitise_tensor(done, "done"))

        return summary

    def reset(self) -> dict[str, Any]:
        """
        Reset the environment.

        Returns:
            Dict with reset obs summary.

        Raises:
            IsaacMCPError(ENV_INSTANTIATE_FAILED): if no env is open.
        """
        if self._env is None:
            raise IsaacMCPError(
                message="No environment is instantiated",
                error_code=ErrorCodes.ENV_INSTANTIATE_FAILED,
                suggestions=["Call isaac_lab__instantiate_env first"],
            )

        try:
            result = self._env.reset()
        except Exception as exc:
            raise IsaacMCPError(
                message=f"Environment reset failed: {exc}",
                error_code=ErrorCodes.ENV_INSTANTIATE_FAILED,
                suggestions=["Check that the environment is still valid"],
            ) from exc

        obs = result[0] if isinstance(result, tuple) else result
        summary: dict[str, Any] = {}
        summary.update(_sanitise_tensor(obs, "obs"))
        return summary

    def close(self) -> None:
        """Close the environment and release the handle."""
        if self._env is None:
            return
        try:
            self._env.close()
        except Exception as exc:
            _logger.warning(f"Error closing env: {exc}")
        finally:
            self._env = None
        _logger.info("Environment closed")

    # ------------------------------------------------------------------
    # Property
    # ------------------------------------------------------------------

    @property
    def env_handle(self) -> Any:
        """The raw gymnasium environment, or None if not instantiated."""
        return self._env
