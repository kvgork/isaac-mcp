"""
Scene and asset management tools.

Covers: load_usd, spawn_prim, despawn_prim, set_prim_pose, get_prim_pose,
        list_prims, get_assets_root.

All pxr / isaacsim imports are lazy (inside function bodies) to honour the
Isaac Sim import-ordering constraint.
"""

from __future__ import annotations

from typing import Any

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
    validate_quat_xyzw,
    validate_usd_path,
    validate_vec3,
)

_logger = get_logger("tools.scene_asset")

_ALLOWED_PRIM_TYPES = {"Cube", "Sphere", "Cylinder", "Xform"}


def load_usd(usd_path: str, prim_path: str) -> OperationResult:
    """
    Load a USD file onto the stage at the given prim path.

    Args:
        usd_path: Absolute filesystem path or omniverse:// URL to the USD file.
        prim_path: Target prim path on the stage (e.g. "/World/Robot").

    Returns:
        OperationResult confirming load.
    """
    result = require_running()
    if isinstance(result, OperationResult):
        return result

    try:
        validate_usd_path(usd_path)
        validate_prim_path(prim_path)
    except IsaacMCPError as e:
        return error_result(e.message, error_code=e.error_code, suggestions=e.suggestions)

    try:
        from isaacsim.core.utils.stage import add_reference_to_stage  # noqa: PLC0415

        add_reference_to_stage(usd_path=usd_path, prim_path=prim_path)
        _logger.info(f"load_usd succeeded: {usd_path} -> {prim_path}")
        return success_result({"usd_path": usd_path, "prim_path": prim_path})
    except IsaacMCPError as e:
        return error_result(e.message, error_code=e.error_code, suggestions=e.suggestions)
    except Exception as e:
        _logger.exception("load_usd failed", error=str(e))
        return error_result(f"Failed to load USD: {e}", error_code=ErrorCodes.USD_LOAD_FAILED)


def spawn_prim(
    prim_type: str,
    prim_path: str,
    position: list[float] | None = None,
    orientation: list[float] | None = None,
    scale: list[float] | None = None,
) -> OperationResult:
    """
    Spawn a geometric prim on the stage.

    Args:
        prim_type: One of "Cube", "Sphere", "Cylinder", "Xform".
        prim_path: Target prim path (e.g. "/World/MyCube").
        position: Optional [x, y, z] position in meters.
        orientation: Optional [x, y, z, w] quaternion (Isaac Lab convention).
        scale: Optional [x, y, z] scale factors.

    Returns:
        OperationResult with prim_path on success.
    """
    result = require_running()
    if isinstance(result, OperationResult):
        return result

    if prim_type not in _ALLOWED_PRIM_TYPES:
        return error_result(
            f"Invalid prim_type '{prim_type}'. Must be one of {sorted(_ALLOWED_PRIM_TYPES)}.",
            error_code=ErrorCodes.INVALID_PARAMETER,
            suggestions=[f"Use one of: {', '.join(sorted(_ALLOWED_PRIM_TYPES))}"],
        )

    try:
        validate_prim_path(prim_path)
        if position is not None:
            validate_vec3(position, "position")
        if orientation is not None:
            validate_quat_xyzw(orientation)
        if scale is not None:
            validate_vec3(scale, "scale")
    except IsaacMCPError as e:
        return error_result(e.message, error_code=e.error_code, suggestions=e.suggestions)

    try:
        from pxr import Gf, UsdGeom  # noqa: PLC0415

        _type_map = {
            "Cube": UsdGeom.Cube,
            "Sphere": UsdGeom.Sphere,
            "Cylinder": UsdGeom.Cylinder,
            "Xform": UsdGeom.Xform,
        }

        # Get stage
        from isaacsim.core.utils.stage import get_current_stage  # noqa: PLC0415

        stage = get_current_stage()

        # Check if prim already exists
        existing = stage.GetPrimAtPath(prim_path)
        if existing and existing.IsValid():
            return error_result(
                f"Prim already exists at '{prim_path}'.",
                error_code=ErrorCodes.PRIM_ALREADY_EXISTS,
                suggestions=[
                    f"Choose a different prim path or call isaac_sim__despawn_prim('{prim_path}') first"
                ],
            )

        prim_cls = _type_map[prim_type]
        prim_cls.Define(stage, prim_path)

        # Apply transforms via XformCommonAPI
        prim = stage.GetPrimAtPath(prim_path)
        xform_api = UsdGeom.XformCommonAPI(prim)

        if position is not None:
            pos = validate_vec3(position, "position")
            xform_api.SetTranslate(Gf.Vec3d(*pos))

        if orientation is not None:
            ox, oy, oz, ow = validate_quat_xyzw(orientation)
            # USD uses degrees for rotation — convert quat to euler is complex;
            # store as orient attribute directly via Xformable
            xformable = UsdGeom.Xformable(prim)
            orient_attr = xformable.AddOrientOp()
            orient_attr.Set(Gf.Quatf(ow, ox, oy, oz))

        if scale is not None:
            sc = validate_vec3(scale, "scale")
            xform_api.SetScale(Gf.Vec3f(*sc))

        _logger.info(f"spawn_prim succeeded: {prim_type} at {prim_path}")
        return success_result({"prim_type": prim_type, "prim_path": prim_path})

    except IsaacMCPError as e:
        return error_result(e.message, error_code=e.error_code, suggestions=e.suggestions)
    except Exception as e:
        _logger.exception("spawn_prim failed", error=str(e))
        return error_result(f"Failed to spawn prim: {e}", error_code=ErrorCodes.UNKNOWN_ERROR)


def despawn_prim(prim_path: str) -> OperationResult:
    """
    Remove a prim from the stage.

    Args:
        prim_path: Path of the prim to remove (e.g. "/World/MyCube").

    Returns:
        OperationResult confirming removal.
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
                suggestions=["List prims with isaac_sim__list_prims to verify the path"],
            )
        stage.RemovePrim(prim_path)
        _logger.info(f"despawn_prim succeeded: {prim_path}")
        return success_result({"prim_path": prim_path, "message": "Prim removed"})
    except IsaacMCPError as e:
        return error_result(e.message, error_code=e.error_code, suggestions=e.suggestions)
    except Exception as e:
        _logger.exception("despawn_prim failed", error=str(e))
        return error_result(f"Failed to despawn prim: {e}", error_code=ErrorCodes.UNKNOWN_ERROR)


def set_prim_pose(
    prim_path: str, position: list[float], orientation: list[float]
) -> OperationResult:
    """
    Set the world-frame pose of a prim.

    Args:
        prim_path: Path of the target prim.
        position: [x, y, z] position in meters.
        orientation: [x, y, z, w] quaternion (Isaac Lab convention).

    Returns:
        OperationResult confirming pose update.
    """
    result = require_running()
    if isinstance(result, OperationResult):
        return result

    try:
        validate_prim_path(prim_path)
        pos = validate_vec3(position, "position")
        ox, oy, oz, ow = validate_quat_xyzw(orientation)
    except IsaacMCPError as e:
        return error_result(e.message, error_code=e.error_code, suggestions=e.suggestions)

    try:
        from isaacsim.core.utils.stage import get_current_stage  # noqa: PLC0415
        from pxr import Gf, UsdGeom  # noqa: PLC0415

        stage = get_current_stage()
        prim = stage.GetPrimAtPath(prim_path)
        if not prim or not prim.IsValid():
            return error_result(
                f"Prim not found at '{prim_path}'.",
                error_code=ErrorCodes.PRIM_NOT_FOUND,
                suggestions=["List prims with isaac_sim__list_prims"],
            )

        xform_api = UsdGeom.XformCommonAPI(prim)
        xform_api.SetTranslate(Gf.Vec3d(*pos))

        xformable = UsdGeom.Xformable(prim)
        orient_attr = xformable.AddOrientOp()
        orient_attr.Set(Gf.Quatf(ow, ox, oy, oz))

        _logger.info(f"set_prim_pose succeeded: {prim_path}")
        return success_result(
            {
                "prim_path": prim_path,
                "position": list(pos),
                "orientation": [ox, oy, oz, ow],
            }
        )
    except IsaacMCPError as e:
        return error_result(e.message, error_code=e.error_code, suggestions=e.suggestions)
    except Exception as e:
        _logger.exception("set_prim_pose failed", error=str(e))
        return error_result(f"Failed to set prim pose: {e}", error_code=ErrorCodes.UNKNOWN_ERROR)


def get_prim_pose(prim_path: str) -> OperationResult:
    """
    Get the world-frame pose of a prim.

    Args:
        prim_path: Path of the target prim.

    Returns:
        OperationResult with position [x,y,z] and orientation [x,y,z,w].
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
        from pxr import UsdGeom  # noqa: PLC0415

        stage = get_current_stage()
        prim = stage.GetPrimAtPath(prim_path)
        if not prim or not prim.IsValid():
            return error_result(
                f"Prim not found at '{prim_path}'.",
                error_code=ErrorCodes.PRIM_NOT_FOUND,
                suggestions=["List prims with isaac_sim__list_prims"],
            )

        xformable = UsdGeom.XformCache()
        xform = xformable.GetLocalToWorldTransform(prim)
        translation = xform.ExtractTranslation()
        rotation = xform.ExtractRotationQuat()
        imag = rotation.GetImaginary()

        pos = (float(translation[0]), float(translation[1]), float(translation[2]))
        ori = (float(imag[0]), float(imag[1]), float(imag[2]), float(rotation.GetReal()))

        _logger.info(f"get_prim_pose succeeded: {prim_path}")
        return success_result(
            {
                "prim_path": prim_path,
                "position": list(pos),
                "orientation": list(ori),
            }
        )
    except IsaacMCPError as e:
        return error_result(e.message, error_code=e.error_code, suggestions=e.suggestions)
    except Exception as e:
        _logger.exception("get_prim_pose failed", error=str(e))
        return error_result(f"Failed to get prim pose: {e}", error_code=ErrorCodes.UNKNOWN_ERROR)


def list_prims(root: str = "/World", max_depth: int = 3) -> OperationResult:
    """
    List prims on the stage starting from the given root.

    Args:
        root: Root prim path to start from (default "/World").
        max_depth: Maximum recursion depth (default 3).

    Returns:
        OperationResult with a list of prim paths.
    """
    result = require_running()
    if isinstance(result, OperationResult):
        return result

    try:
        validate_prim_path(root)
    except IsaacMCPError as e:
        return error_result(e.message, error_code=e.error_code, suggestions=e.suggestions)

    if not isinstance(max_depth, int) or max_depth < 1:
        return error_result(
            f"max_depth must be a positive integer, got {max_depth!r}",
            error_code=ErrorCodes.INVALID_PARAMETER,
            suggestions=["Use max_depth >= 1"],
        )

    try:
        from isaacsim.core.utils.stage import get_current_stage  # noqa: PLC0415

        stage = get_current_stage()
        root_prim = stage.GetPrimAtPath(root)
        if not root_prim or not root_prim.IsValid():
            return error_result(
                f"Root prim not found at '{root}'.",
                error_code=ErrorCodes.PRIM_NOT_FOUND,
                suggestions=["Use '/World' as root or check the stage"],
            )

        prims: list[dict] = []

        def _collect(prim: Any, depth: int) -> None:
            if depth > max_depth:
                return
            path = str(prim.GetPath())
            type_name = prim.GetTypeName()
            prims.append({"path": path, "type": type_name, "depth": depth})
            for child in prim.GetChildren():
                _collect(child, depth + 1)

        _collect(root_prim, 0)
        _logger.info(f"list_prims found {len(prims)} prims under {root}")
        return success_result(
            {"root": root, "max_depth": max_depth, "prims": prims, "count": len(prims)}
        )
    except IsaacMCPError as e:
        return error_result(e.message, error_code=e.error_code, suggestions=e.suggestions)
    except Exception as e:
        _logger.exception("list_prims failed", error=str(e))
        return error_result(f"Failed to list prims: {e}", error_code=ErrorCodes.UNKNOWN_ERROR)


def get_assets_root() -> OperationResult:
    """
    Return the Isaac Sim assets root path (Nucleus or local cache).

    Returns:
        OperationResult with assets_root_path string.
    """
    result = require_running()
    if isinstance(result, OperationResult):
        return result

    try:
        from isaacsim.storage.native import get_assets_root_path  # noqa: PLC0415

        assets_root = get_assets_root_path()
        _logger.info(f"get_assets_root: {assets_root}")
        return success_result({"assets_root_path": assets_root})
    except IsaacMCPError as e:
        return error_result(e.message, error_code=e.error_code, suggestions=e.suggestions)
    except Exception as e:
        _logger.exception("get_assets_root failed", error=str(e))
        return error_result(f"Failed to get assets root: {e}", error_code=ErrorCodes.UNKNOWN_ERROR)
