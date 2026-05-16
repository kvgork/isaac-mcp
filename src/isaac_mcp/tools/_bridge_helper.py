"""
Bridge helper: thin accessors for SimAppManager used by all tool modules.

Provides `get_sim_app()`, `require_running()`, and `require_world()` so
individual tool functions don't repeat the guard boilerplate.
"""

from __future__ import annotations

from typing import Any

from isaac_mcp.bridge.sim_app import SimAppManager
from isaac_mcp.utils.operation_result import ErrorCodes, OperationResult, error_result


def get_sim_app() -> SimAppManager:
    """Return the process-wide SimAppManager singleton."""
    return SimAppManager()


def require_running() -> SimAppManager | OperationResult:
    """
    Return the SimAppManager if the simulation is running, else an error OperationResult.

    Tool functions should pattern-match on OperationResult:

        result = require_running()
        if isinstance(result, OperationResult):
            return result
        sim = result  # SimAppManager
    """
    sim = SimAppManager()
    if sim.is_terminal():
        return error_result(
            "SimulationApp was shut down in this process. Restart the server to start a new simulation.",
            error_code=ErrorCodes.SIM_LIFECYCLE_TERMINAL,
            suggestions=[
                "Restart the isaac-mcp-server process",
                "This is an Isaac Sim limitation — SimulationApp can only run once per process",
            ],
        )
    if not sim.is_running():
        return error_result(
            "Simulation is not running. Call isaac_sim__start first.",
            error_code=ErrorCodes.SIM_NOT_RUNNING,
            suggestions=[
                "Call isaac_sim__start to boot the SimulationApp",
                "Example: isaac_sim__start(headless=True)",
            ],
        )
    return sim


def require_world() -> Any:
    """
    Return the World object if simulation is running, else an error OperationResult.

    Internally calls require_running() first, then SimAppManager.get_world().
    Returns either a World instance (Any) or OperationResult on error.
    """
    from isaac_mcp.utils.exceptions import IsaacMCPError  # noqa: PLC0415

    result = require_running()
    if isinstance(result, OperationResult):
        return result

    sim: SimAppManager = result  # type: ignore[assignment]
    try:
        return sim.get_world()
    except IsaacMCPError as e:
        return error_result(e.message, error_code=e.error_code, suggestions=e.suggestions)
