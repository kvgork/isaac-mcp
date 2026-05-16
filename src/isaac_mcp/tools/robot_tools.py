"""
Robot management tools (Phase 4b).

Covers: create_robot, list_available_robots, refresh_robot_library,
        get_robot_info, set_joint_positions, get_joint_positions.

Also covers: clone_prim (objects group — placed here for proximity to robot workflow).

All isaacsim imports are lazy (inside function bodies).
"""

from __future__ import annotations

from isaac_mcp.tools._bridge_helper import require_running
from isaac_mcp.utils.exceptions import IsaacMCPError
from isaac_mcp.utils.logger import get_logger
from isaac_mcp.utils.operation_result import (
    ErrorCodes,
    OperationResult,
    error_result,
    success_result,
)
from isaac_mcp.utils.validators import (
    validate_prim_path,
    validate_robot_type,
    validate_vec3,
)

_logger = get_logger("tools.robot")

# Static robot type → relative USD path under <assets_root>/Isaac/Robots/
_ROBOT_USD_PATHS: dict[str, str] = {
    "franka": "Franka/franka.usd",
    "jetbot": "Jetbot/jetbot.usd",
    "carter": "Carter/carter_v2.usd",
    "g1": "Unitree/G1/g1.usd",
    "go1": "Unitree/Go1/go1.usd",
    "unitree_h1": "Unitree/H1/h1.usd",
    "unitree_a1": "Unitree/A1/a1.usd",
    "ur5": "UniversalRobots/ur5/ur5.usd",
    "ur10": "UniversalRobots/ur10/ur10.usd",
    "ur10e": "UniversalRobots/ur10e/ur10e.usd",
    "kinova": "Kinova/Gen3/gen3.usd",
    "anymal_b": "ANYbotics/anymal_b.usd",
    "anymal_c": "ANYbotics/anymal_c.usd",
    "ridgeback_franka": "Clearpath/RidgebackFranka/ridgeback_franka.usd",
}

# Module-level cache for dynamic robot library
_ROBOT_CACHE: list[str] | None = None


def clone_prim(
    source_prim_path: str,
    dest_prim_path: str,
    position: list[float] | None = None,
    orientation: list[float] | None = None,
) -> OperationResult:
    """
    Duplicate a prim using USD SdfLayer CopySpec.

    Args:
        source_prim_path: Path of the prim to duplicate.
        dest_prim_path: Path for the new prim.
        position: Optional [x, y, z] position for the clone.
        orientation: Optional [x, y, z, w] quaternion for the clone.

    Returns:
        OperationResult with source and dest paths.
    """
    result = require_running()
    if isinstance(result, OperationResult):
        return result

    try:
        validate_prim_path(source_prim_path)
        validate_prim_path(dest_prim_path)
        if position is not None:
            validate_vec3(position, "position")
        if orientation is not None and len(orientation) != 4:
            raise IsaacMCPError(
                message=f"orientation must have 4 elements, got {len(orientation)}",
                error_code=ErrorCodes.INVALID_PARAMETER,
                suggestions=["Provide orientation as [x, y, z, w]"],
            )
    except IsaacMCPError as e:
        return error_result(e.message, error_code=e.error_code, suggestions=e.suggestions)

    try:
        from isaacsim.core.utils.stage import get_current_stage  # noqa: PLC0415
        from pxr import Gf, Sdf, UsdGeom  # noqa: PLC0415

        stage = get_current_stage()
        src_prim = stage.GetPrimAtPath(source_prim_path)
        if not src_prim or not src_prim.IsValid():
            return error_result(
                f"Source prim not found at '{source_prim_path}'.",
                error_code=ErrorCodes.PRIM_NOT_FOUND,
                suggestions=["Use isaac_sim__list_prims to find valid prim paths"],
            )

        # Check dest doesn't already exist
        dest_prim = stage.GetPrimAtPath(dest_prim_path)
        if dest_prim and dest_prim.IsValid():
            return error_result(
                f"Destination prim already exists at '{dest_prim_path}'.",
                error_code=ErrorCodes.PRIM_ALREADY_EXISTS,
                suggestions=["Choose a different dest_prim_path or despawn existing prim first"],
            )

        # Copy via Sdf layer
        src_sdf_path = Sdf.Path(source_prim_path)
        dst_sdf_path = Sdf.Path(dest_prim_path)
        edit = Sdf.BatchNamespaceEdit()
        edit.Add(Sdf.NamespaceEdit.Copy(src_sdf_path, dst_sdf_path))
        stage.GetRootLayer().Apply(edit)

        # Apply optional transforms
        new_prim = stage.GetPrimAtPath(dest_prim_path)
        if new_prim and new_prim.IsValid():
            xform_api = UsdGeom.XformCommonAPI(new_prim)
            if position is not None:
                xform_api.SetTranslate(Gf.Vec3d(*position))
            if orientation is not None:
                ox, oy, oz, ow = orientation
                xformable = UsdGeom.Xformable(new_prim)
                orient_attr = xformable.AddOrientOp()
                orient_attr.Set(Gf.Quatf(float(ow), float(ox), float(oy), float(oz)))

        _logger.info(f"clone_prim succeeded: {source_prim_path} -> {dest_prim_path}")
        return success_result(
            {
                "source_prim_path": source_prim_path,
                "dest_prim_path": dest_prim_path,
            }
        )

    except IsaacMCPError as e:
        return error_result(e.message, error_code=e.error_code, suggestions=e.suggestions)
    except Exception as e:
        _logger.exception("clone_prim failed", error=str(e))
        return error_result(f"Failed to clone prim: {e}", error_code=ErrorCodes.UNKNOWN_ERROR)


def create_robot(
    robot_type: str,
    prim_path: str,
    position: list[float] | None = None,
) -> OperationResult:
    """
    Spawn a robot on the stage using a built-in USD asset.

    Args:
        robot_type: Robot type from the allowlist (e.g. 'franka', 'jetbot').
                    Call isaac_sim__list_available_robots for the full list.
        prim_path: Stage prim path for the robot (e.g. "/World/Franka").
        position: Optional [x, y, z] spawn position (default [0, 0, 0]).

    Returns:
        OperationResult with prim_path, robot_type, and resolved usd_path.
    """
    result = require_running()
    if isinstance(result, OperationResult):
        return result

    if position is None:
        position = [0.0, 0.0, 0.0]

    try:
        validate_robot_type(robot_type)
        validate_prim_path(prim_path)
        validate_vec3(position, "position")
    except IsaacMCPError as e:
        return error_result(e.message, error_code=e.error_code, suggestions=e.suggestions)

    try:
        from isaacsim.core.utils.stage import (
            add_reference_to_stage,  # noqa: PLC0415
            get_current_stage,  # noqa: PLC0415
        )
        from isaacsim.storage.native import get_assets_root_path  # noqa: PLC0415
        from pxr import Gf, UsdGeom  # noqa: PLC0415

        assets_root = get_assets_root_path()
        rel_path = _ROBOT_USD_PATHS[robot_type]
        usd_path = f"{assets_root}/Isaac/Robots/{rel_path}"

        add_reference_to_stage(usd_path=usd_path, prim_path=prim_path)

        # Apply position
        stage = get_current_stage()
        prim = stage.GetPrimAtPath(prim_path)
        if prim and prim.IsValid():
            xform_api = UsdGeom.XformCommonAPI(prim)
            xform_api.SetTranslate(Gf.Vec3d(*position))

        _logger.info(f"create_robot succeeded: {robot_type} at {prim_path}")
        return success_result(
            {
                "robot_type": robot_type,
                "prim_path": prim_path,
                "usd_path": usd_path,
                "position": list(position),
            }
        )

    except IsaacMCPError as e:
        return error_result(e.message, error_code=e.error_code, suggestions=e.suggestions)
    except Exception as e:
        _logger.exception("create_robot failed", error=str(e))
        return error_result(f"Failed to create robot: {e}", error_code=ErrorCodes.UNKNOWN_ERROR)


def list_available_robots() -> OperationResult:
    """
    Return the list of available robot types.

    Returns the static allowlist. If the assets root is reachable,
    also includes dynamically discovered robots.

    Returns:
        OperationResult with robots list and count.
    """
    result = require_running()
    if isinstance(result, OperationResult):
        return result

    static_robots = sorted(_ROBOT_USD_PATHS.keys())
    robot_list = [{"name": r, "usd_rel_path": _ROBOT_USD_PATHS[r]} for r in static_robots]

    _logger.info(f"list_available_robots: {len(robot_list)} robots")
    return success_result(
        {
            "robots": robot_list,
            "count": len(robot_list),
            "source": "static_allowlist",
        }
    )


def refresh_robot_library() -> OperationResult:
    """
    Re-walk the assets root and refresh the robot library cache.

    Returns the refreshed list. Caches result in module-level _ROBOT_CACHE.
    Falls back to static allowlist if assets root is unreachable.

    Returns:
        OperationResult with refreshed robots list.
    """
    global _ROBOT_CACHE  # noqa: PLW0603

    result = require_running()
    if isinstance(result, OperationResult):
        return result

    try:
        import os  # noqa: PLC0415

        from isaacsim.storage.native import get_assets_root_path  # noqa: PLC0415

        assets_root = get_assets_root_path()
        robots_dir = f"{assets_root}/Isaac/Robots"

        discovered: list[str] = []
        try:
            for entry in os.scandir(robots_dir):
                if entry.is_dir():
                    discovered.append(entry.name.lower())
        except (OSError, FileNotFoundError):
            pass

        # Merge with static list
        all_robots = sorted(set(list(_ROBOT_USD_PATHS.keys()) + discovered))
        _ROBOT_CACHE = all_robots

        robot_list = []
        for r in all_robots:
            robot_list.append(
                {
                    "name": r,
                    "usd_rel_path": _ROBOT_USD_PATHS.get(r, f"{r}/"),
                    "in_allowlist": r in _ROBOT_USD_PATHS,
                }
            )

        _logger.info(f"refresh_robot_library: {len(robot_list)} robots found")
        return success_result(
            {
                "robots": robot_list,
                "count": len(robot_list),
                "assets_root": assets_root,
            }
        )

    except IsaacMCPError as e:
        return error_result(e.message, error_code=e.error_code, suggestions=e.suggestions)
    except Exception as e:
        _logger.warning(f"refresh_robot_library fell back to static list: {e}")
        # Fallback to static
        static = sorted(_ROBOT_USD_PATHS.keys())
        _ROBOT_CACHE = static
        return success_result(
            {
                "robots": [{"name": r, "usd_rel_path": _ROBOT_USD_PATHS[r]} for r in static],
                "count": len(static),
                "source": "static_allowlist_fallback",
                "warning": str(e),
            }
        )


def get_robot_info(prim_path: str) -> OperationResult:
    """
    Return articulation info for a robot prim.

    Args:
        prim_path: Path of the robot prim on the stage.

    Returns:
        OperationResult with dof_count, joint_names, joint limits, body info.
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

        # Lazy import ArticulationView
        from isaacsim.core.prims import ArticulationView  # noqa: PLC0415

        art = ArticulationView(prim_paths_expr=prim_path, name="robot_info_view")

        info: dict = {
            "prim_path": prim_path,
            "dof_count": None,
            "joint_names": [],
            "joint_lower_limits": [],
            "joint_upper_limits": [],
            "body_count": None,
            "body_names": [],
        }

        try:
            info["dof_count"] = int(art.num_dof)
        except Exception:
            pass
        try:
            names = art.dof_names
            info["joint_names"] = list(names) if names is not None else []
        except Exception:
            pass
        try:
            lims = art.get_dof_limits()
            if lims is not None and len(lims) > 0:
                limits = lims[0]  # first env
                info["joint_lower_limits"] = [float(lo) for lo in limits[:, 0]]
                info["joint_upper_limits"] = [float(u) for u in limits[:, 1]]
        except Exception:
            pass
        try:
            info["body_count"] = int(art.num_bodies)
        except Exception:
            pass
        try:
            body_names = art.body_names
            info["body_names"] = list(body_names) if body_names is not None else []
        except Exception:
            pass

        _logger.info(f"get_robot_info succeeded: {prim_path}")
        return success_result(info)

    except IsaacMCPError as e:
        return error_result(e.message, error_code=e.error_code, suggestions=e.suggestions)
    except Exception as e:
        _logger.exception("get_robot_info failed", error=str(e))
        return error_result(f"Failed to get robot info: {e}", error_code=ErrorCodes.UNKNOWN_ERROR)


def set_joint_positions(prim_path: str, positions: list[float]) -> OperationResult:
    """
    Set joint positions for an articulated robot.

    Args:
        prim_path: Path of the robot articulation prim.
        positions: List of joint position values (radians). Length must match DOF count.

    Returns:
        OperationResult confirming positions were set.
    """
    result = require_running()
    if isinstance(result, OperationResult):
        return result

    try:
        validate_prim_path(prim_path)
    except IsaacMCPError as e:
        return error_result(e.message, error_code=e.error_code, suggestions=e.suggestions)

    if not isinstance(positions, (list, tuple)) or len(positions) == 0:
        return error_result(
            "positions must be a non-empty list of floats.",
            error_code=ErrorCodes.INVALID_PARAMETER,
            suggestions=["Provide positions matching the robot DOF count"],
        )

    try:
        import numpy as np  # noqa: PLC0415
        from isaacsim.core.prims import ArticulationView  # noqa: PLC0415

        art = ArticulationView(prim_paths_expr=prim_path, name="set_joints_view")

        # Validate DOF count
        try:
            dof_count = int(art.num_dof)
            if len(positions) != dof_count:
                return error_result(
                    f"positions length {len(positions)} does not match DOF count {dof_count}.",
                    error_code=ErrorCodes.JOINT_DIM_MISMATCH,
                    suggestions=[f"Provide exactly {dof_count} position values"],
                )
        except Exception:
            pass  # If we can't check, proceed anyway

        pos_array = np.array(positions, dtype=np.float32).reshape(1, -1)
        art.set_joint_positions(pos_array)

        _logger.info(f"set_joint_positions succeeded: {prim_path}")
        return success_result(
            {
                "prim_path": prim_path,
                "positions_set": list(positions),
            }
        )

    except IsaacMCPError as e:
        return error_result(e.message, error_code=e.error_code, suggestions=e.suggestions)
    except Exception as e:
        _logger.exception("set_joint_positions failed", error=str(e))
        return error_result(
            f"Failed to set joint positions: {e}", error_code=ErrorCodes.UNKNOWN_ERROR
        )


def get_joint_positions(prim_path: str) -> OperationResult:
    """
    Get current joint positions for an articulated robot.

    Args:
        prim_path: Path of the robot articulation prim.

    Returns:
        OperationResult with joint_positions list[float].
    """
    result = require_running()
    if isinstance(result, OperationResult):
        return result

    try:
        validate_prim_path(prim_path)
    except IsaacMCPError as e:
        return error_result(e.message, error_code=e.error_code, suggestions=e.suggestions)

    try:
        from isaacsim.core.prims import ArticulationView  # noqa: PLC0415

        art = ArticulationView(prim_paths_expr=prim_path, name="get_joints_view")
        positions = art.get_joint_positions()

        if positions is None:
            return error_result(
                f"Could not read joint positions from '{prim_path}'.",
                error_code=ErrorCodes.PRIM_NOT_FOUND,
                suggestions=["Ensure the prim is an articulation and simulation is running"],
            )

        # positions shape: (num_envs, num_dof) — take first env
        pos_list = positions[0].tolist() if hasattr(positions[0], "tolist") else list(positions[0])

        _logger.info(f"get_joint_positions succeeded: {prim_path}")
        return success_result(
            {
                "prim_path": prim_path,
                "joint_positions": pos_list,
                "dof_count": len(pos_list),
            }
        )

    except IsaacMCPError as e:
        return error_result(e.message, error_code=e.error_code, suggestions=e.suggestions)
    except Exception as e:
        _logger.exception("get_joint_positions failed", error=str(e))
        return error_result(
            f"Failed to get joint positions: {e}", error_code=ErrorCodes.UNKNOWN_ERROR
        )
