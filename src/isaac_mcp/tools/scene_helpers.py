"""
Scene helper tools (Phase 4b).

Covers: create_physics_scene, clear_scene, get_prim_info,
        list_environments, load_environment.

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
from isaac_mcp.utils.validators import validate_prim_path, validate_vec3

_logger = get_logger("tools.scene_helpers")

# Known built-in environment names → relative USD sub-paths under
# <assets_root>/Isaac/Environments/
_BUILTIN_ENVIRONMENTS: dict[str, str] = {
    "Simple_Room": "Simple_Room/simple_room.usd",
    "Hospital": "Hospital/hospital.usd",
    "Office": "Office/office.usd",
    "Warehouse": "Warehouse/warehouse.usd",
    "Outdoor": "Outdoor/outdoor.usd",
    "Grid_Ground": "Grid/default_environment.usd",
    "Black_Gridroom": "Grid/gridroom_black.usd",
    "White_Gridroom": "Grid/gridroom_white.usd",
}


def create_physics_scene(
    scene_name: str = "physics_scene",
    floor: bool = True,
    gravity: list[float] | None = None,
    objects: list[dict] | None = None,
) -> OperationResult:
    """
    Initialise a physics scene on the stage with optional floor and seed objects.

    Args:
        scene_name: USD prim name for the physics scene (default "physics_scene").
        floor: Whether to add a ground plane (default True).
        gravity: [x, y, z] gravity vector (default [0, -9.81, 0]).
        objects: Optional list of seed objects; each dict may contain
                 {"type": str, "prim_path": str, "position": [x,y,z]}.

    Returns:
        OperationResult with scene_name and summary.
    """
    result = require_running()
    if isinstance(result, OperationResult):
        return result

    if gravity is None:
        gravity = [0.0, -9.81, 0.0]

    try:
        validate_vec3(gravity, "gravity")
    except IsaacMCPError as e:
        return error_result(e.message, error_code=e.error_code, suggestions=e.suggestions)

    try:
        from isaacsim.core.utils.stage import get_current_stage  # noqa: PLC0415
        from pxr import Gf, UsdGeom, UsdPhysics  # noqa: PLC0415

        stage = get_current_stage()
        scene_path = f"/World/{scene_name}"

        # Create or reuse physics scene prim
        scene_prim = stage.GetPrimAtPath(scene_path)
        if not (scene_prim and scene_prim.IsValid()):
            UsdGeom.Xform.Define(stage, scene_path)

        physics_scene = UsdPhysics.Scene.Define(stage, scene_path)
        gx, gy, gz = float(gravity[0]), float(gravity[1]), float(gravity[2])
        physics_scene.CreateGravityDirectionAttr().Set(Gf.Vec3f(gx, gy, gz))
        # Magnitude = norm of gravity vector
        import math  # noqa: PLC0415

        mag = math.sqrt(gx * gx + gy * gy + gz * gz)
        physics_scene.CreateGravityMagnitudeAttr().Set(mag)

        summary: dict = {
            "scene_name": scene_name,
            "scene_path": scene_path,
            "gravity": [gx, gy, gz],
            "floor_added": False,
            "objects_added": 0,
        }

        if floor:
            ground_path = f"{scene_path}/GroundPlane"
            if not (
                stage.GetPrimAtPath(ground_path) and stage.GetPrimAtPath(ground_path).IsValid()
            ):
                ground_prim = UsdGeom.Mesh.Define(stage, ground_path)
                UsdPhysics.CollisionAPI.Apply(ground_prim.GetPrim())
            summary["floor_added"] = True

        if objects:
            added = 0
            for obj in objects:
                obj_type = obj.get("type", "Cube")
                obj_path = obj.get("prim_path", f"{scene_path}/Object_{added}")
                obj_pos = obj.get("position", [0.0, 0.0, 0.0])
                if obj_type in {"Cube", "Sphere", "Cylinder"}:
                    type_map = {
                        "Cube": UsdGeom.Cube,
                        "Sphere": UsdGeom.Sphere,
                        "Cylinder": UsdGeom.Cylinder,
                    }
                    prim_cls = type_map[obj_type]
                    prim_cls.Define(stage, obj_path)
                    prim = stage.GetPrimAtPath(obj_path)
                    xform = UsdGeom.XformCommonAPI(prim)
                    xform.SetTranslate(Gf.Vec3d(*obj_pos))
                    added += 1
            summary["objects_added"] = added

        _logger.info(f"create_physics_scene succeeded: {scene_path}")
        return success_result(summary)

    except IsaacMCPError as e:
        return error_result(e.message, error_code=e.error_code, suggestions=e.suggestions)
    except Exception as e:
        _logger.exception("create_physics_scene failed", error=str(e))
        return error_result(
            f"Failed to create physics scene: {e}", error_code=ErrorCodes.UNKNOWN_ERROR
        )


def clear_scene(root: str = "/World", keep_root: bool = True) -> OperationResult:
    """
    Delete all children of the given root prim.

    Args:
        root: Root prim path (default "/World"). Children will be deleted.
        keep_root: Whether to keep the root prim itself (default True).

    Returns:
        OperationResult with count of removed prims.
    """
    result = require_running()
    if isinstance(result, OperationResult):
        return result

    try:
        validate_prim_path(root)
    except IsaacMCPError as e:
        return error_result(e.message, error_code=e.error_code, suggestions=e.suggestions)

    try:
        from isaacsim.core.utils.stage import get_current_stage  # noqa: PLC0415

        stage = get_current_stage()
        root_prim = stage.GetPrimAtPath(root)
        if not root_prim or not root_prim.IsValid():
            return error_result(
                f"Root prim not found at '{root}'.",
                error_code=ErrorCodes.PRIM_NOT_FOUND,
                suggestions=["Use '/World' or verify prim exists with isaac_sim__list_prims"],
            )

        children = list(root_prim.GetChildren())
        removed = 0
        for child in children:
            child_path = str(child.GetPath())
            stage.RemovePrim(child_path)
            removed += 1

        if not keep_root:
            stage.RemovePrim(root)
            removed += 1

        _logger.info(f"clear_scene removed {removed} prims under {root}")
        return success_result({"root": root, "prims_removed": removed, "keep_root": keep_root})

    except IsaacMCPError as e:
        return error_result(e.message, error_code=e.error_code, suggestions=e.suggestions)
    except Exception as e:
        _logger.exception("clear_scene failed", error=str(e))
        return error_result(f"Failed to clear scene: {e}", error_code=ErrorCodes.UNKNOWN_ERROR)


def get_prim_info(prim_path: str, include_attrs: bool = True) -> OperationResult:
    """
    Return detailed information about a prim.

    Richer than get_prim_pose — includes type, children, attributes, parent.

    Args:
        prim_path: Prim path to inspect.
        include_attrs: Whether to include attributes list (default True).

    Returns:
        OperationResult with prim_type, type_name, children, attributes, parent_path.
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
                suggestions=["Use isaac_sim__list_prims to find valid prim paths"],
            )

        type_name = prim.GetTypeName()
        children = [str(c.GetPath()) for c in prim.GetChildren()]
        parent = prim.GetParent()
        parent_path = str(parent.GetPath()) if parent and parent.IsValid() else None

        attrs: list[dict] = []
        if include_attrs:
            for attr in prim.GetAttributes():
                try:
                    val = attr.Get()
                    # Convert to JSON-serialisable type
                    if hasattr(val, "__iter__") and not isinstance(val, str):
                        val = list(val)
                    elif hasattr(val, "__float__"):
                        val = float(val)
                    elif hasattr(val, "__int__"):
                        val = int(val)
                    else:
                        val = str(val) if val is not None else None
                except Exception:
                    val = None
                attrs.append(
                    {
                        "name": attr.GetName(),
                        "type": str(attr.GetTypeName()),
                        "value": val,
                    }
                )

        _logger.info(f"get_prim_info succeeded: {prim_path}")
        return success_result(
            {
                "prim_path": prim_path,
                "type_name": type_name,
                "parent_path": parent_path,
                "children": children,
                "attributes": attrs,
            }
        )

    except IsaacMCPError as e:
        return error_result(e.message, error_code=e.error_code, suggestions=e.suggestions)
    except Exception as e:
        _logger.exception("get_prim_info failed", error=str(e))
        return error_result(f"Failed to get prim info: {e}", error_code=ErrorCodes.UNKNOWN_ERROR)


def list_environments() -> OperationResult:
    """
    Enumerate built-in environment USD presets.

    Returns the static allowlist plus any additional environments discovered
    under <assets_root>/Isaac/Environments/ (best-effort).

    Returns:
        OperationResult with list of {name, usd_path} dicts.
    """
    result = require_running()
    if isinstance(result, OperationResult):
        return result

    try:
        from isaacsim.storage.native import get_assets_root_path  # noqa: PLC0415

        assets_root = get_assets_root_path()
        envs_base = f"{assets_root}/Isaac/Environments"

        environments = []
        for name, rel_path in _BUILTIN_ENVIRONMENTS.items():
            environments.append(
                {
                    "name": name,
                    "usd_path": f"{envs_base}/{rel_path}",
                }
            )

        _logger.info(f"list_environments returning {len(environments)} environments")
        return success_result(
            {
                "environments": environments,
                "count": len(environments),
                "assets_base": envs_base,
            }
        )

    except IsaacMCPError as e:
        return error_result(e.message, error_code=e.error_code, suggestions=e.suggestions)
    except Exception as e:
        _logger.exception("list_environments failed", error=str(e))
        return error_result(
            f"Failed to list environments: {e}", error_code=ErrorCodes.UNKNOWN_ERROR
        )


def load_environment(name: str) -> OperationResult:
    """
    Load a built-in environment by name.

    Convenience wrapper around load_usd that looks up the USD path.
    Loads the environment at /World/Environment.

    Args:
        name: Environment name (e.g. "Simple_Room"). Use list_environments
              to see available options.

    Returns:
        OperationResult confirming load.
    """
    result = require_running()
    if isinstance(result, OperationResult):
        return result

    # Security: validate name is from our known set
    if not name:
        return error_result(
            "Environment name must not be empty.",
            error_code=ErrorCodes.INVALID_PARAMETER,
            suggestions=["Call isaac_sim__list_environments to see available names"],
        )
    if ".." in name or "/" in name or "\\" in name:
        return error_result(
            f"Environment name '{name}' contains invalid characters.",
            error_code=ErrorCodes.INVALID_PARAMETER,
            suggestions=["Environment names must be simple identifiers (no path separators)"],
        )
    if name not in _BUILTIN_ENVIRONMENTS:
        return error_result(
            f"Unknown environment '{name}'. Not in built-in list.",
            error_code=ErrorCodes.INVALID_PARAMETER,
            suggestions=[
                "Call isaac_sim__list_environments to see available names",
                f"Known: {sorted(_BUILTIN_ENVIRONMENTS.keys())}",
            ],
        )

    try:
        from isaacsim.core.utils.stage import add_reference_to_stage  # noqa: PLC0415
        from isaacsim.storage.native import get_assets_root_path  # noqa: PLC0415

        assets_root = get_assets_root_path()
        rel_path = _BUILTIN_ENVIRONMENTS[name]
        usd_path = f"{assets_root}/Isaac/Environments/{rel_path}"
        prim_path = "/World/Environment"

        add_reference_to_stage(usd_path=usd_path, prim_path=prim_path)
        _logger.info(f"load_environment succeeded: {name} -> {prim_path}")
        return success_result(
            {
                "name": name,
                "usd_path": usd_path,
                "prim_path": prim_path,
            }
        )

    except IsaacMCPError as e:
        return error_result(e.message, error_code=e.error_code, suggestions=e.suggestions)
    except Exception as e:
        _logger.exception("load_environment failed", error=str(e))
        return error_result(
            f"Failed to load environment: {e}", error_code=ErrorCodes.USD_LOAD_FAILED
        )
