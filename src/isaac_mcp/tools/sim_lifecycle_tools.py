"""
Isaac Sim lifecycle tools.

Covers: start_sim, shutdown_sim, step_sim, reset_sim, get_sim_status.

All functions are sync and return OperationResult. No isaacsim imports
at module top-level — all Isaac imports happen inside function bodies
(via SimAppManager) to honour the import-ordering constraint.

RuntimeLock integration (H2 fix):
  - start_sim: after ensure_app() succeeds, acquires the singleton RuntimeLock
    as "in_process". If the lock is already held, the sim is immediately shut
    down (rollback) and an error is returned.
  - shutdown_sim: after sim.shutdown() succeeds, calls release("in_process") on
    the singleton lock. Tolerated silently if not held (e.g. server restart).
"""

from __future__ import annotations

from isaac_mcp.bridge.runtime_lock import get_runtime_lock
from isaac_mcp.bridge.sim_app import SimAppManager
from isaac_mcp.tools._bridge_helper import require_running
from isaac_mcp.utils.exceptions import IsaacMCPError
from isaac_mcp.utils.logger import get_logger
from isaac_mcp.utils.operation_result import (
    ErrorCodes,
    OperationResult,
    error_result,
    success_result,
)
from isaac_mcp.utils.validators import validate_positive

_logger = get_logger("tools.sim_lifecycle")


def start_sim(
    headless: bool = True,
    physics_dt: float = 1 / 60,
    rendering_dt: float = 1 / 60,
) -> OperationResult:
    """
    Boot the Isaac Sim SimulationApp and acquire the in-process RuntimeLock.

    This call may take 30–60 s on first boot while Isaac Sim initialises.
    Subsequent calls with matching settings are idempotent and return quickly.

    If the RuntimeLock is already held (e.g. by a training subprocess) the sim
    is immediately shut down (rollback) and RUNTIME_LOCKED is returned.  This
    enforces constraint C5/C6: a train subprocess and an in-process SimulationApp
    must never run concurrently.

    Args:
        headless: Run without a display window (default True).
        physics_dt: Physics time step in seconds (default 1/60).
        rendering_dt: Rendering time step in seconds (default 1/60).

    Returns:
        OperationResult with sim info dict on success.
    """
    try:
        validate_positive(physics_dt, "physics_dt")
        validate_positive(rendering_dt, "rendering_dt")
        sim = SimAppManager()
        sim.ensure_app(headless=headless, physics_dt=physics_dt, rendering_dt=rendering_dt)

        # Acquire the RuntimeLock as "in_process" so train_start / play_start
        # will see the lock and refuse to launch a subprocess.
        lock = get_runtime_lock()
        if not lock.acquire("in_process"):
            # Lock already held — roll back the sim we just booted.
            current = lock.current_owner()
            _logger.warning(f"start_sim: RuntimeLock already held by {current!r}; rolling back sim")
            try:
                sim.shutdown()
            except Exception as _exc:
                _logger.warning(f"start_sim rollback shutdown failed: {_exc}")
            return error_result(
                f"Cannot start sim: RuntimeLock is already held by {current!r}. "
                "Stop the training job first.",
                error_code=ErrorCodes.RUNTIME_LOCKED,
                suggestions=[
                    "Stop the training job with isaac_lab__train_stop first",
                    f"Current lock owner: {current}",
                ],
            )

        _logger.info("start_sim succeeded", headless=headless)
        return success_result({"message": "Isaac Sim started", **sim.info})
    except IsaacMCPError as e:
        return error_result(e.message, error_code=e.error_code, suggestions=e.suggestions)
    except Exception as e:
        _logger.exception("start_sim failed", error=str(e))
        return error_result(f"Unexpected error: {e}", error_code=ErrorCodes.SIM_BOOT_FAILED)


def shutdown_sim() -> OperationResult:
    """
    Shut down the SimulationApp and release the in-process RuntimeLock.

    After shutdown, the process is in terminal state — no further Isaac Sim
    tools can be used until the server process is restarted.

    Returns:
        OperationResult confirming shutdown.
    """
    try:
        sim = SimAppManager()
        if not sim.is_running():
            return error_result(
                "Simulation is not running — nothing to shut down.",
                error_code=ErrorCodes.SIM_NOT_RUNNING,
                suggestions=["Call isaac_sim__start first"],
            )
        sim.shutdown()

        # Release the RuntimeLock.  Silently tolerated if not held (e.g. the
        # server was restarted after a previous shutdown, or start_sim was
        # called before this fix was deployed).
        lock = get_runtime_lock()
        lock.release("in_process")

        _logger.info("shutdown_sim succeeded")
        return success_result({"message": "Isaac Sim shut down. Server process is now terminal."})
    except Exception as e:
        _logger.exception("shutdown_sim failed", error=str(e))
        return error_result(
            f"Unexpected error during shutdown: {e}", error_code=ErrorCodes.UNKNOWN_ERROR
        )


def step_sim(n: int = 1, render: bool = True) -> OperationResult:
    """
    Step the simulation forward by n physics ticks.

    Args:
        n: Number of steps to advance (default 1, must be >= 1).
        render: Whether to render each frame (default True).

    Returns:
        OperationResult with step count on success.
    """
    result = require_running()
    if isinstance(result, OperationResult):
        return result
    sim: SimAppManager = result  # type: ignore[assignment]

    if not isinstance(n, int) or n < 1:
        return error_result(
            f"Parameter 'n' must be a positive integer, got {n!r}",
            error_code=ErrorCodes.INVALID_PARAMETER,
            suggestions=["Pass n >= 1, e.g. n=10"],
        )

    try:
        for _ in range(n):
            sim.step(render=render)
        _logger.info(f"step_sim completed {n} step(s)")
        return success_result({"steps_completed": n, "render": render})
    except IsaacMCPError as e:
        return error_result(e.message, error_code=e.error_code, suggestions=e.suggestions)
    except Exception as e:
        _logger.exception("step_sim failed", error=str(e))
        return error_result(
            f"Unexpected error during step: {e}", error_code=ErrorCodes.UNKNOWN_ERROR
        )


def reset_sim() -> OperationResult:
    """
    Reset the simulation world to its initial state.

    Returns:
        OperationResult confirming reset.
    """
    result = require_running()
    if isinstance(result, OperationResult):
        return result
    sim: SimAppManager = result  # type: ignore[assignment]

    try:
        sim.reset()
        _logger.info("reset_sim succeeded")
        return success_result({"message": "Simulation world reset"})
    except IsaacMCPError as e:
        return error_result(e.message, error_code=e.error_code, suggestions=e.suggestions)
    except Exception as e:
        _logger.exception("reset_sim failed", error=str(e))
        return error_result(
            f"Unexpected error during reset: {e}", error_code=ErrorCodes.UNKNOWN_ERROR
        )


def get_sim_status() -> OperationResult:
    """
    Return the current simulation status.

    Returns:
        OperationResult with keys: running, headless, physics_dt, rendering_dt, terminal.
    """
    try:
        sim = SimAppManager()
        return success_result(sim.info)
    except Exception as e:
        _logger.exception("get_sim_status failed", error=str(e))
        return error_result(f"Unexpected error: {e}", error_code=ErrorCodes.UNKNOWN_ERROR)
