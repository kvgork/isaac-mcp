"""
Material management tools (Phase 4b).

Covers: create_material, apply_material.

All pxr / omni imports are lazy (inside function bodies).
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
from isaac_mcp.utils.validators import validate_material_type, validate_prim_path

_logger = get_logger("tools.material")


def create_material(
    prim_path: str,
    material_type: str = "OmniPBR",
    base_color: list[float] | None = None,
    roughness: float = 0.5,
    metallic: float = 0.0,
) -> OperationResult:
    """
    Create a USD material on the stage.

    Args:
        prim_path: Target prim path for the material (e.g. "/World/Materials/Mat").
        material_type: One of OmniPBR, OmniGlass, UsdPreviewSurface.
        base_color: [r, g, b] base color (default [0.5, 0.5, 0.5]).
        roughness: Roughness value 0-1 (default 0.5).
        metallic: Metallic value 0-1 (default 0.0).

    Returns:
        OperationResult with prim_path and material_type.
    """
    result = require_running()
    if isinstance(result, OperationResult):
        return result

    if base_color is None:
        base_color = [0.5, 0.5, 0.5]

    try:
        validate_prim_path(prim_path)
        validate_material_type(material_type)
        if len(base_color) != 3:
            raise IsaacMCPError(
                message=f"base_color must have 3 elements [r, g, b], got {len(base_color)}",
                error_code=ErrorCodes.INVALID_PARAMETER,
                suggestions=["Provide base_color as [r, g, b] floats in [0, 1]"],
            )
    except IsaacMCPError as e:
        return error_result(e.message, error_code=e.error_code, suggestions=e.suggestions)

    try:
        from isaacsim.core.utils.stage import get_current_stage  # noqa: PLC0415
        from pxr import Gf, Sdf, UsdShade  # noqa: PLC0415

        stage = get_current_stage()

        # Create Material prim
        material = UsdShade.Material.Define(stage, prim_path)

        # Create a shader inside the material
        shader_path = f"{prim_path}/Shader"
        shader = UsdShade.Shader.Define(stage, shader_path)

        if material_type == "OmniPBR":
            shader.CreateIdAttr("OmniPBR")
            r, g, b = float(base_color[0]), float(base_color[1]), float(base_color[2])
            shader.CreateInput("diffuse_color_constant", Sdf.ValueTypeNames.Color3f).Set(
                Gf.Vec3f(r, g, b)
            )
            shader.CreateInput("reflection_roughness_constant", Sdf.ValueTypeNames.Float).Set(
                float(roughness)
            )
            shader.CreateInput("metallic_constant", Sdf.ValueTypeNames.Float).Set(float(metallic))
        elif material_type == "OmniGlass":
            shader.CreateIdAttr("OmniGlass")
            r, g, b = float(base_color[0]), float(base_color[1]), float(base_color[2])
            shader.CreateInput("glass_color", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(r, g, b))
            shader.CreateInput("glass_roughness", Sdf.ValueTypeNames.Float).Set(float(roughness))
        else:  # UsdPreviewSurface
            shader.CreateIdAttr("UsdPreviewSurface")
            r, g, b = float(base_color[0]), float(base_color[1]), float(base_color[2])
            shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(r, g, b))
            shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(float(roughness))
            shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(float(metallic))

        # Connect shader output to material surface
        shader_out = shader.CreateOutput("surface", Sdf.ValueTypeNames.Token)
        material.CreateSurfaceOutput().ConnectToSource(shader_out)

        _logger.info(f"create_material succeeded: {material_type} at {prim_path}")
        return success_result(
            {
                "prim_path": prim_path,
                "material_type": material_type,
                "base_color": [float(c) for c in base_color],
                "roughness": roughness,
                "metallic": metallic,
            }
        )

    except IsaacMCPError as e:
        return error_result(e.message, error_code=e.error_code, suggestions=e.suggestions)
    except Exception as e:
        _logger.exception("create_material failed", error=str(e))
        return error_result(f"Failed to create material: {e}", error_code=ErrorCodes.UNKNOWN_ERROR)


def apply_material(prim_path: str, material_prim_path: str) -> OperationResult:
    """
    Bind a material to a prim using UsdShade.MaterialBindingAPI.

    Args:
        prim_path: Path of the prim to receive the material.
        material_prim_path: Path of the material prim.

    Returns:
        OperationResult confirming the binding.
    """
    result = require_running()
    if isinstance(result, OperationResult):
        return result

    try:
        validate_prim_path(prim_path)
        validate_prim_path(material_prim_path)
    except IsaacMCPError as e:
        return error_result(e.message, error_code=e.error_code, suggestions=e.suggestions)

    try:
        from isaacsim.core.utils.stage import get_current_stage  # noqa: PLC0415
        from pxr import UsdShade  # noqa: PLC0415

        stage = get_current_stage()

        prim = stage.GetPrimAtPath(prim_path)
        if not prim or not prim.IsValid():
            return error_result(
                f"Target prim not found at '{prim_path}'.",
                error_code=ErrorCodes.PRIM_NOT_FOUND,
                suggestions=["Use isaac_sim__list_prims to find the target prim"],
            )

        mat_prim = stage.GetPrimAtPath(material_prim_path)
        if not mat_prim or not mat_prim.IsValid():
            return error_result(
                f"Material prim not found at '{material_prim_path}'.",
                error_code=ErrorCodes.PRIM_NOT_FOUND,
                suggestions=["Use isaac_sim__create_material first to create the material"],
            )

        material = UsdShade.Material(mat_prim)
        binding_api = UsdShade.MaterialBindingAPI.Apply(prim)
        binding_api.Bind(material)

        _logger.info(f"apply_material succeeded: {material_prim_path} -> {prim_path}")
        return success_result(
            {
                "prim_path": prim_path,
                "material_prim_path": material_prim_path,
            }
        )

    except IsaacMCPError as e:
        return error_result(e.message, error_code=e.error_code, suggestions=e.suggestions)
    except Exception as e:
        _logger.exception("apply_material failed", error=str(e))
        return error_result(f"Failed to apply material: {e}", error_code=ErrorCodes.UNKNOWN_ERROR)
