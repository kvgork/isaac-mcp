"""
Lighting tools (Phase 4b).

Covers: create_light, modify_light.

All pxr / isaacsim imports are lazy (inside function bodies).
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
from isaac_mcp.utils.validators import validate_light_type, validate_prim_path, validate_vec3

_logger = get_logger("tools.lighting")

# Map light_type -> UsdLux class name
_LIGHT_CLASS_MAP = {
    "Distant": "DistantLight",
    "Sphere": "SphereLight",
    "Disk": "DiskLight",
    "Rect": "RectLight",
    "Cylinder": "CylinderLight",
    "Dome": "DomeLight",
}


def create_light(
    prim_path: str,
    light_type: str = "Distant",
    intensity: float = 1000.0,
    color: list[float] | None = None,
    position: list[float] | None = None,
) -> OperationResult:
    """
    Create a USD light on the stage.

    Args:
        prim_path: Target prim path (e.g. "/World/SunLight").
        light_type: One of Distant, Sphere, Disk, Rect, Cylinder, Dome.
        intensity: Light intensity (default 1000.0).
        color: Optional [r, g, b] color (default [1.0, 1.0, 1.0]).
        position: Optional [x, y, z] position (not applicable to Dome/Distant).

    Returns:
        OperationResult with prim_path and light_type.
    """
    result = require_running()
    if isinstance(result, OperationResult):
        return result

    if color is None:
        color = [1.0, 1.0, 1.0]

    try:
        validate_prim_path(prim_path)
        validate_light_type(light_type)
        if position is not None:
            validate_vec3(position, "position")
        if len(color) != 3:
            from isaac_mcp.utils.exceptions import IsaacMCPError as _E  # noqa: PLC0415

            raise _E(
                message=f"color must have 3 elements [r, g, b], got {len(color)}",
                error_code=ErrorCodes.INVALID_PARAMETER,
                suggestions=["Provide color as [r, g, b] floats in [0, 1]"],
            )
    except IsaacMCPError as e:
        return error_result(e.message, error_code=e.error_code, suggestions=e.suggestions)

    try:
        from isaacsim.core.utils.stage import get_current_stage  # noqa: PLC0415
        from pxr import Gf, UsdGeom, UsdLux  # noqa: PLC0415

        stage = get_current_stage()
        class_name = _LIGHT_CLASS_MAP[light_type]
        light_cls = getattr(UsdLux, class_name)
        light_prim = light_cls.Define(stage, prim_path)

        # Set intensity
        light_prim.CreateIntensityAttr().Set(float(intensity))

        # Set color
        r, g, b = float(color[0]), float(color[1]), float(color[2])
        light_prim.CreateColorAttr().Set(Gf.Vec3f(r, g, b))

        # Set position (if applicable)
        if position is not None:
            prim = stage.GetPrimAtPath(prim_path)
            xform_api = UsdGeom.XformCommonAPI(prim)
            xform_api.SetTranslate(Gf.Vec3d(*position))

        _logger.info(f"create_light succeeded: {light_type} at {prim_path}")
        return success_result(
            {
                "prim_path": prim_path,
                "light_type": light_type,
                "intensity": intensity,
                "color": [r, g, b],
            }
        )

    except IsaacMCPError as e:
        return error_result(e.message, error_code=e.error_code, suggestions=e.suggestions)
    except Exception as e:
        _logger.exception("create_light failed", error=str(e))
        return error_result(f"Failed to create light: {e}", error_code=ErrorCodes.UNKNOWN_ERROR)


def modify_light(
    prim_path: str,
    intensity: float | None = None,
    color: list[float] | None = None,
    position: list[float] | None = None,
) -> OperationResult:
    """
    Modify properties of an existing light prim.

    Args:
        prim_path: Path of the light prim to modify.
        intensity: New intensity value (optional).
        color: New [r, g, b] color (optional).
        position: New [x, y, z] position (optional).

    Returns:
        OperationResult with updated properties.
    """
    result = require_running()
    if isinstance(result, OperationResult):
        return result

    try:
        validate_prim_path(prim_path)
        if position is not None:
            validate_vec3(position, "position")
        if color is not None and len(color) != 3:
            from isaac_mcp.utils.exceptions import IsaacMCPError as _E  # noqa: PLC0415

            raise _E(
                message=f"color must have 3 elements [r, g, b], got {len(color)}",
                error_code=ErrorCodes.INVALID_PARAMETER,
                suggestions=["Provide color as [r, g, b] floats in [0, 1]"],
            )
    except IsaacMCPError as e:
        return error_result(e.message, error_code=e.error_code, suggestions=e.suggestions)

    if intensity is None and color is None and position is None:
        return error_result(
            "At least one of intensity, color, or position must be specified.",
            error_code=ErrorCodes.INVALID_PARAMETER,
            suggestions=["Provide intensity, color, or position to modify the light"],
        )

    try:
        from isaacsim.core.utils.stage import get_current_stage  # noqa: PLC0415
        from pxr import Gf, UsdGeom, UsdLux  # noqa: PLC0415

        stage = get_current_stage()
        prim = stage.GetPrimAtPath(prim_path)
        if not prim or not prim.IsValid():
            return error_result(
                f"Prim not found at '{prim_path}'.",
                error_code=ErrorCodes.PRIM_NOT_FOUND,
                suggestions=["Use isaac_sim__list_prims or isaac_sim__create_light first"],
            )

        # Try to get light API — works for any UsdLux light
        light_api = UsdLux.LightAPI(prim)
        updated: dict = {"prim_path": prim_path}

        if intensity is not None:
            light_api.CreateIntensityAttr().Set(float(intensity))
            updated["intensity"] = intensity

        if color is not None:
            r, g, b = float(color[0]), float(color[1]), float(color[2])
            light_api.CreateColorAttr().Set(Gf.Vec3f(r, g, b))
            updated["color"] = [r, g, b]

        if position is not None:
            xform_api = UsdGeom.XformCommonAPI(prim)
            xform_api.SetTranslate(Gf.Vec3d(*position))
            updated["position"] = list(position)

        _logger.info(f"modify_light succeeded: {prim_path}")
        return success_result(updated)

    except IsaacMCPError as e:
        return error_result(e.message, error_code=e.error_code, suggestions=e.suggestions)
    except Exception as e:
        _logger.exception("modify_light failed", error=str(e))
        return error_result(f"Failed to modify light: {e}", error_code=ErrorCodes.UNKNOWN_ERROR)
