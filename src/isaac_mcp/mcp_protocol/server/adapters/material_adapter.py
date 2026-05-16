"""
MCP adapter for isaac_sim__* material tools (Phase 4b).

Registers: isaac_sim__create_material, isaac_sim__apply_material.
"""

from __future__ import annotations

from isaac_mcp.mcp_protocol.server.mcp_tool import MCPTool
from isaac_mcp.tools.material_tools import apply_material, create_material


def get_tools() -> list[MCPTool]:
    """Return MCP tool definitions for material tools."""
    return [
        MCPTool(
            name="isaac_sim__create_material",
            description=(
                "Create a USD material on the stage. "
                "Supports OmniPBR, OmniGlass, and UsdPreviewSurface material types."
            ),
            parameters={
                "properties": {
                    "prim_path": {
                        "type": "string",
                        "description": "Target prim path for the material (e.g. '/World/Materials/Mat').",
                    },
                    "material_type": {
                        "type": "string",
                        "enum": ["OmniPBR", "OmniGlass", "UsdPreviewSurface"],
                        "description": "Material type (default 'OmniPBR').",
                        "default": "OmniPBR",
                    },
                    "base_color": {
                        "type": "array",
                        "items": {"type": "number"},
                        "minItems": 3,
                        "maxItems": 3,
                        "description": "Base color [r, g, b] in [0, 1] (default [0.5, 0.5, 0.5]).",
                    },
                    "roughness": {
                        "type": "number",
                        "minimum": 0.0,
                        "maximum": 1.0,
                        "description": "Roughness value 0-1 (default 0.5).",
                        "default": 0.5,
                    },
                    "metallic": {
                        "type": "number",
                        "minimum": 0.0,
                        "maximum": 1.0,
                        "description": "Metallic value 0-1 (default 0.0).",
                        "default": 0.0,
                    },
                },
                "required": ["prim_path"],
                "additionalProperties": False,
            },
            handler=create_material,
        ),
        MCPTool(
            name="isaac_sim__apply_material",
            description=(
                "Bind a material prim to another prim using UsdShade.MaterialBindingAPI. "
                "Create the material first with isaac_sim__create_material."
            ),
            parameters={
                "properties": {
                    "prim_path": {
                        "type": "string",
                        "description": "Path of the prim to receive the material.",
                    },
                    "material_prim_path": {
                        "type": "string",
                        "description": "Path of the material prim to bind.",
                    },
                },
                "required": ["prim_path", "material_prim_path"],
                "additionalProperties": False,
            },
            handler=apply_material,
        ),
    ]
