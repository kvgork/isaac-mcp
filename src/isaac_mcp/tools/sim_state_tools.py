"""
Simulation state control tools (Phase 4b).

Covers: play, pause, stop, set_physics_params, get_isaac_logs,
        get_physics_state, get_joint_config.

All isaacsim imports are lazy (inside function bodies).
"""

from __future__ import annotations

from typing import Any

from isaac_mcp.tools._bridge_helper import require_running
from isaac_mcp.utils.exceptions import IsaacMCPError
from isaac_mcp.utils.logger import enable_capture, get_log_tail, get_logger
from isaac_mcp.utils.operation_result import (
    ErrorCodes,
    OperationResult,
    error_result,
    success_result,
)
from isaac_mcp.utils.validators import validate_prim_path

_logger = get_logger("tools.sim_state")

_VALID_LOG_LEVELS = {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}


def _get_world() -> Any:
    """Try World.instance(), fall back to SimAppManager.get_world()."""
    try:
        from isaacsim.core.api.world import World  # noqa: PLC0415

        instance_fn = getattr(World, "instance", None)
        if instance_fn is not None and callable(instance_fn):
            world = instance_fn()
            if world is not None:
                return world
    except Exception:
        pass

    # Fall back to SimAppManager
    from isaac_mcp.bridge.sim_app import SimAppManager  # noqa: PLC0415

    sim = SimAppManager()
    return sim.get_world()


def play() -> OperationResult:
    """
    Start (or resume) physics simulation.

    Equivalent to pressing Play in the Isaac Sim UI.

    Returns:
        OperationResult confirming play state.
    """
    result = require_running()
    if isinstance(result, OperationResult):
        return result

    try:
        world = _get_world()
        world.play()
        _logger.info("play() called")
        return success_result({"message": "Simulation playing", "state": "playing"})

    except IsaacMCPError as e:
        return error_result(e.message, error_code=e.error_code, suggestions=e.suggestions)
    except Exception as e:
        _logger.exception("play failed", error=str(e))
        return error_result(f"Failed to play simulation: {e}", error_code=ErrorCodes.UNKNOWN_ERROR)


def pause() -> OperationResult:
    """
    Pause physics simulation.

    Returns:
        OperationResult confirming pause state.
    """
    result = require_running()
    if isinstance(result, OperationResult):
        return result

    try:
        world = _get_world()
        world.pause()
        _logger.info("pause() called")
        return success_result({"message": "Simulation paused", "state": "paused"})

    except IsaacMCPError as e:
        return error_result(e.message, error_code=e.error_code, suggestions=e.suggestions)
    except Exception as e:
        _logger.exception("pause failed", error=str(e))
        return error_result(f"Failed to pause simulation: {e}", error_code=ErrorCodes.UNKNOWN_ERROR)


def stop() -> OperationResult:
    """
    Stop physics simulation (resets to initial state).

    This is distinct from isaac_sim__shutdown — the SimulationApp remains alive.

    Returns:
        OperationResult confirming stop state.
    """
    result = require_running()
    if isinstance(result, OperationResult):
        return result

    try:
        world = _get_world()
        world.stop()
        _logger.info("stop() called")
        return success_result(
            {"message": "Simulation stopped (reset to initial state)", "state": "stopped"}
        )

    except IsaacMCPError as e:
        return error_result(e.message, error_code=e.error_code, suggestions=e.suggestions)
    except Exception as e:
        _logger.exception("stop failed", error=str(e))
        return error_result(f"Failed to stop simulation: {e}", error_code=ErrorCodes.UNKNOWN_ERROR)


def set_physics_params(
    gravity: list[float] | None = None,
    dt: float | None = None,
    solver_position_iterations: int | None = None,
    solver_velocity_iterations: int | None = None,
) -> OperationResult:
    """
    Update physics simulation parameters.

    Args:
        gravity: Optional [x, y, z] gravity vector (m/s^2).
        dt: Optional physics time step in seconds.
        solver_position_iterations: Optional position solver iterations (1-255).
        solver_velocity_iterations: Optional velocity solver iterations (1-255).

    Returns:
        OperationResult with updated parameters.
    """
    result = require_running()
    if isinstance(result, OperationResult):
        return result

    if (
        gravity is None
        and dt is None
        and solver_position_iterations is None
        and solver_velocity_iterations is None
    ):
        return error_result(
            "At least one parameter must be specified.",
            error_code=ErrorCodes.PHYSICS_PARAMS_INVALID,
            suggestions=[
                "Provide gravity, dt, solver_position_iterations, or solver_velocity_iterations"
            ],
        )

    # Validate inputs
    if gravity is not None and len(gravity) != 3:
        return error_result(
            f"gravity must have 3 elements [x, y, z], got {len(gravity)}",
            error_code=ErrorCodes.PHYSICS_PARAMS_INVALID,
            suggestions=["Provide gravity as [x, y, z], e.g. [0, -9.81, 0]"],
        )
    if dt is not None and dt <= 0:
        return error_result(
            f"dt must be strictly positive, got {dt}",
            error_code=ErrorCodes.PHYSICS_PARAMS_INVALID,
            suggestions=["Use a positive dt, e.g. 1/60 = 0.01667"],
        )
    if solver_position_iterations is not None and not (1 <= solver_position_iterations <= 255):
        return error_result(
            f"solver_position_iterations must be in [1, 255], got {solver_position_iterations}",
            error_code=ErrorCodes.PHYSICS_PARAMS_INVALID,
            suggestions=["Use a value between 1 and 255"],
        )
    if solver_velocity_iterations is not None and not (1 <= solver_velocity_iterations <= 255):
        return error_result(
            f"solver_velocity_iterations must be in [1, 255], got {solver_velocity_iterations}",
            error_code=ErrorCodes.PHYSICS_PARAMS_INVALID,
            suggestions=["Use a value between 1 and 255"],
        )

    try:
        world = _get_world()
        physics_ctx = world.get_physics_context()
        updated: dict = {}

        if gravity is not None:
            physics_ctx.set_gravity(tuple(gravity))
            updated["gravity"] = list(gravity)

        if dt is not None:
            physics_ctx.set_physics_dt(dt)
            updated["dt"] = dt

        if solver_position_iterations is not None:
            physics_ctx.set_solver_type("TGS")
            physics_ctx.set_num_position_iterations(solver_position_iterations)
            updated["solver_position_iterations"] = solver_position_iterations

        if solver_velocity_iterations is not None:
            physics_ctx.set_num_velocity_iterations(solver_velocity_iterations)
            updated["solver_velocity_iterations"] = solver_velocity_iterations

        _logger.info(f"set_physics_params succeeded: {updated}")
        return success_result({"updated": updated})

    except IsaacMCPError as e:
        return error_result(e.message, error_code=e.error_code, suggestions=e.suggestions)
    except Exception as e:
        _logger.exception("set_physics_params failed", error=str(e))
        return error_result(
            f"Failed to set physics params: {e}", error_code=ErrorCodes.UNKNOWN_ERROR
        )


def get_isaac_logs(level: str = "INFO", max_lines: int = 100) -> OperationResult:
    """
    Return recent Isaac MCP log entries from the in-memory ring buffer.

    Args:
        level: Minimum log level to include: DEBUG, INFO, WARNING, ERROR, CRITICAL.
        max_lines: Maximum number of log lines to return (default 100).

    Returns:
        OperationResult with log lines list and count.
    """
    # Enable capture lazily on first call
    enable_capture()

    level_upper = level.upper()
    if level_upper not in _VALID_LOG_LEVELS:
        return error_result(
            f"Invalid log level '{level}'. Must be one of: {sorted(_VALID_LOG_LEVELS)}",
            error_code=ErrorCodes.INVALID_PARAMETER,
            suggestions=[f"Use one of: {', '.join(sorted(_VALID_LOG_LEVELS))}"],
        )

    if not isinstance(max_lines, int) or max_lines < 1:
        return error_result(
            f"max_lines must be a positive integer, got {max_lines!r}",
            error_code=ErrorCodes.INVALID_PARAMETER,
            suggestions=["Use max_lines >= 1"],
        )

    lines = get_log_tail(level=level_upper, max_lines=max_lines)
    return success_result(
        {
            "level_filter": level_upper,
            "max_lines": max_lines,
            "lines": lines,
            "count": len(lines),
        }
    )


def get_physics_state() -> OperationResult:
    """
    Return the current physics simulation state.

    Returns:
        OperationResult with is_playing, is_paused, is_stopped, physics_dt,
        rendering_dt, gravity, sim_time.
    """
    result = require_running()
    if isinstance(result, OperationResult):
        return result

    try:
        from isaac_mcp.bridge.sim_app import SimAppManager  # noqa: PLC0415

        sim = SimAppManager()
        info = sim.info

        state: dict = {
            "is_playing": False,
            "is_paused": False,
            "is_stopped": True,
            "physics_dt": info.get("physics_dt"),
            "rendering_dt": info.get("rendering_dt"),
            "gravity": [0.0, -9.81, 0.0],  # default
            "sim_time": 0.0,
        }

        # Try to get world state
        try:
            world = _get_world()
            if world is not None:
                try:
                    state["is_playing"] = bool(world.is_playing())
                    state["is_paused"] = bool(world.is_paused())
                    state["is_stopped"] = bool(world.is_stopped())
                except Exception:
                    pass
                try:
                    state["sim_time"] = float(world.current_time)
                except Exception:
                    pass
                try:
                    ctx = world.get_physics_context()
                    grav = ctx.get_gravity()
                    state["gravity"] = list(grav) if grav else [0.0, -9.81, 0.0]
                    state["physics_dt"] = float(ctx.get_physics_dt())
                except Exception:
                    pass
        except Exception:
            pass

        _logger.info("get_physics_state succeeded")
        return success_result(state)

    except IsaacMCPError as e:
        return error_result(e.message, error_code=e.error_code, suggestions=e.suggestions)
    except Exception as e:
        _logger.exception("get_physics_state failed", error=str(e))
        return error_result(
            f"Failed to get physics state: {e}", error_code=ErrorCodes.UNKNOWN_ERROR
        )


def get_joint_config(prim_path: str) -> OperationResult:
    """
    Return detailed joint configuration for an articulated robot.

    Returns joint names, types, limits, max efforts/velocities,
    stiffness and damping.

    Args:
        prim_path: Path of the robot articulation prim.

    Returns:
        OperationResult with joint configuration dict.
    """
    result = require_running()
    if isinstance(result, OperationResult):
        return result

    try:
        validate_prim_path(prim_path)
    except IsaacMCPError as e:
        return error_result(e.message, error_code=e.error_code, suggestions=e.suggestions)

    try:
        from isaacsim.core.utils.stage import get_current_stage  # noqa: PLC0415

        stage = get_current_stage()
        prim = stage.GetPrimAtPath(prim_path)
        if not prim or not prim.IsValid():
            return error_result(
                f"Prim not found at '{prim_path}'.",
                error_code=ErrorCodes.PRIM_NOT_FOUND,
                suggestions=["Use isaac_sim__list_prims to find the robot path"],
            )

        from isaacsim.core.prims import ArticulationView  # noqa: PLC0415

        art = ArticulationView(prim_paths_expr=prim_path, name="joint_config_view")

        config: dict = {
            "prim_path": prim_path,
            "names": [],
            "types": [],
            "lower_limits": [],
            "upper_limits": [],
            "max_efforts": [],
            "max_velocities": [],
            "stiffness": [],
            "damping": [],
        }

        try:
            names = art.dof_names
            config["names"] = list(names) if names is not None else []
        except Exception:
            pass

        try:
            lims = art.get_dof_limits()
            if lims is not None and len(lims) > 0:
                limits = lims[0]
                config["lower_limits"] = [float(lo) for lo in limits[:, 0]]
                config["upper_limits"] = [float(u) for u in limits[:, 1]]
        except Exception:
            pass

        try:
            max_efforts = art.get_max_efforts()
            if max_efforts is not None and len(max_efforts) > 0:
                config["max_efforts"] = [float(e) for e in max_efforts[0]]
        except Exception:
            pass

        try:
            max_vels = art.get_max_joint_velocities()
            if max_vels is not None and len(max_vels) > 0:
                config["max_velocities"] = [float(v) for v in max_vels[0]]
        except Exception:
            pass

        try:
            stiffness = art.get_gains()
            if stiffness is not None and len(stiffness) == 2:
                kp, kd = stiffness
                if kp is not None and len(kp) > 0:
                    config["stiffness"] = [float(k) for k in kp[0]]
                if kd is not None and len(kd) > 0:
                    config["damping"] = [float(k) for k in kd[0]]
        except Exception:
            pass

        _logger.info(f"get_joint_config succeeded: {prim_path}")
        return success_result(config)

    except IsaacMCPError as e:
        return error_result(e.message, error_code=e.error_code, suggestions=e.suggestions)
    except Exception as e:
        _logger.exception("get_joint_config failed", error=str(e))
        return error_result(f"Failed to get joint config: {e}", error_code=ErrorCodes.UNKNOWN_ERROR)
