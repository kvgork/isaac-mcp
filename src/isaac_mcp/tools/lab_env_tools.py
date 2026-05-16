"""
Isaac Lab environment inspection tools.

Tools:
- list_tasks(filter="")         — list gymnasium-registered Isaac Lab tasks
- task_info(task)               — get obs/action space info for a task
- instantiate_env(task, ...)    — instantiate a gymnasium env
- env_step(actions)             — step the instantiated env
- env_reset()                   — reset the instantiated env
- env_close()                   — close the instantiated env

All functions return OperationResult. The LabRuntime singleton is
created lazily on first call and reused.
"""

from __future__ import annotations

from isaac_mcp.bridge.lab_runtime import LabRuntime
from isaac_mcp.bridge.runtime_lock import RuntimeLock
from isaac_mcp.config import IsaacMCPSettings
from isaac_mcp.utils.exceptions import IsaacMCPError
from isaac_mcp.utils.logger import get_logger
from isaac_mcp.utils.operation_result import (
    ErrorCodes,
    OperationResult,
    error_result,
    success_result,
)
from isaac_mcp.utils.validators import validate_task_name

_logger = get_logger("tools.lab_env")

# Module-level singleton
_runtime: LabRuntime | None = None


def _get_runtime() -> LabRuntime:
    global _runtime
    if _runtime is None:
        _runtime = LabRuntime()
    return _runtime


def _get_lock() -> RuntimeLock:
    settings = IsaacMCPSettings.from_env()
    return RuntimeLock(settings.lock_path)


# ---------------------------------------------------------------------------
# Tools
# ---------------------------------------------------------------------------


def list_tasks(filter: str = "") -> OperationResult:
    """
    List Isaac Lab gymnasium-registered tasks.

    Args:
        filter: Optional substring to filter task names (case-insensitive).

    Returns:
        OperationResult with {"tasks": [...], "count": N}.
    """
    try:
        runtime = _get_runtime()
        tasks = runtime.list_tasks(filter=filter)
        return success_result({"tasks": tasks, "count": len(tasks), "filter": filter})
    except IsaacMCPError as exc:
        return error_result(exc.message, error_code=exc.error_code, suggestions=exc.suggestions)
    except Exception as exc:
        _logger.exception("list_tasks failed", error=str(exc))
        return error_result(f"Unexpected error: {exc}", error_code=ErrorCodes.UNKNOWN_ERROR)


def task_info(task: str) -> OperationResult:
    """
    Return observation/action space info for an Isaac Lab task.

    Args:
        task: Gymnasium task id (e.g. "Isaac-Cartpole-v0").

    Returns:
        OperationResult with task metadata.
    """
    try:
        validate_task_name(task)
        runtime = _get_runtime()
        info = runtime.get_task_info(task)
        return success_result(info)
    except IsaacMCPError as exc:
        return error_result(exc.message, error_code=exc.error_code, suggestions=exc.suggestions)
    except Exception as exc:
        _logger.exception("task_info failed", error=str(exc))
        return error_result(f"Unexpected error: {exc}", error_code=ErrorCodes.UNKNOWN_ERROR)


def instantiate_env(
    task: str,
    num_envs: int = 4,
    device: str = "cuda:0",
) -> OperationResult:
    """
    Instantiate an Isaac Lab gymnasium environment.

    Acquires the RuntimeLock (blocks if a training subprocess is running).

    Args:
        task: Gymnasium task id.
        num_envs: Number of parallel environments (default 4).
        device: Compute device, e.g. "cuda:0" or "cpu".

    Returns:
        OperationResult confirming instantiation.
    """
    import re

    try:
        validate_task_name(task)
    except IsaacMCPError as exc:
        return error_result(exc.message, error_code=exc.error_code, suggestions=exc.suggestions)

    if not re.match(r"^(cuda:\d+|cpu)$", device):
        return error_result(
            f"Invalid device '{device}' — must match cuda:<N> or 'cpu'",
            error_code=ErrorCodes.INVALID_PARAMETER,
            suggestions=["Use 'cuda:0', 'cuda:1', or 'cpu'"],
        )

    if num_envs < 1:
        return error_result(
            f"num_envs must be >= 1, got {num_envs}",
            error_code=ErrorCodes.INVALID_PARAMETER,
            suggestions=["Pass num_envs >= 1"],
        )

    # Check runtime lock — must not proceed if a train subprocess is running
    lock = _get_lock()
    owner = lock.current_owner()
    if owner is not None and owner.startswith("train_subprocess:"):
        return error_result(
            f"Cannot instantiate env: runtime lock held by {owner!r}",
            error_code=ErrorCodes.RUNTIME_LOCKED,
            suggestions=[
                "Stop the training job with isaac_lab__train_stop first",
                f"Current lock owner: {owner}",
            ],
        )

    # Acquire lock as "in_process"
    if not lock.acquire("in_process"):
        current = lock.current_owner()
        return error_result(
            f"Cannot acquire runtime lock — currently held by {current!r}",
            error_code=ErrorCodes.RUNTIME_LOCKED,
            suggestions=[
                "Stop any running training jobs first",
                f"Current lock owner: {current}",
            ],
        )

    try:
        runtime = _get_runtime()
        runtime.instantiate(task, num_envs=num_envs, device=device)
        return success_result(
            {
                "message": f"Environment '{task}' instantiated",
                "task": task,
                "num_envs": num_envs,
                "device": device,
            }
        )
    except IsaacMCPError as exc:
        lock.release("in_process")
        return error_result(exc.message, error_code=exc.error_code, suggestions=exc.suggestions)
    except Exception as exc:
        lock.release("in_process")
        _logger.exception("instantiate_env failed", error=str(exc))
        return error_result(f"Unexpected error: {exc}", error_code=ErrorCodes.UNKNOWN_ERROR)


def env_step(actions: list[list[float]]) -> OperationResult:
    """
    Step the instantiated environment.

    Args:
        actions: List of action vectors, one per env.

    Returns:
        OperationResult with obs/reward/done summary.
    """
    try:
        runtime = _get_runtime()
        summary = runtime.step(actions)
        return success_result(summary)
    except IsaacMCPError as exc:
        return error_result(exc.message, error_code=exc.error_code, suggestions=exc.suggestions)
    except Exception as exc:
        _logger.exception("env_step failed", error=str(exc))
        return error_result(f"Unexpected error: {exc}", error_code=ErrorCodes.UNKNOWN_ERROR)


def env_reset() -> OperationResult:
    """
    Reset the instantiated environment.

    Returns:
        OperationResult with reset observation summary.
    """
    try:
        runtime = _get_runtime()
        summary = runtime.reset()
        return success_result({"message": "Environment reset", **summary})
    except IsaacMCPError as exc:
        return error_result(exc.message, error_code=exc.error_code, suggestions=exc.suggestions)
    except Exception as exc:
        _logger.exception("env_reset failed", error=str(exc))
        return error_result(f"Unexpected error: {exc}", error_code=ErrorCodes.UNKNOWN_ERROR)


def env_close() -> OperationResult:
    """
    Close the instantiated environment and release the runtime lock.

    Returns:
        OperationResult confirming closure.
    """
    global _runtime
    try:
        if _runtime is None:
            return success_result({"message": "No environment was open"})

        _runtime.close()
        _runtime = None

        # Release in_process lock
        lock = _get_lock()
        owner = lock.current_owner()
        if owner == "in_process":
            lock.release("in_process")

        return success_result({"message": "Environment closed and runtime lock released"})
    except IsaacMCPError as exc:
        return error_result(exc.message, error_code=exc.error_code, suggestions=exc.suggestions)
    except Exception as exc:
        _logger.exception("env_close failed", error=str(exc))
        return error_result(f"Unexpected error: {exc}", error_code=ErrorCodes.UNKNOWN_ERROR)
