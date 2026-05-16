"""
MCP adapter for isaac_sim__* asset helper tools (Phase 4b).

Registers: isaac_sim__import_urdf, isaac_sim__search_usd, isaac_sim__generate_3d.
"""

from __future__ import annotations

from isaac_mcp.mcp_protocol.server.mcp_tool import MCPTool
from isaac_mcp.tools.asset_helpers import generate_3d, import_urdf, search_usd


def get_tools() -> list[MCPTool]:
    """Return MCP tool definitions for asset helper tools."""
    return [
        MCPTool(
            name="isaac_sim__import_urdf",
            description=(
                "Import a URDF file onto the stage using omni.importer.urdf. "
                "The urdf_path must be under $HOME, /tmp, or $ISAAC_ASSETS_ROOT. "
                "NOTE: merge_fixed_joints is broken in Isaac Sim 5.1 (restored in Isaac Lab v2.3.1)."
            ),
            parameters={
                "properties": {
                    "urdf_path": {
                        "type": "string",
                        "description": (
                            "Absolute path to the URDF file. "
                            "Must be under $HOME, /tmp, or $ISAAC_ASSETS_ROOT."
                        ),
                    },
                    "dest_prim_path": {
                        "type": "string",
                        "description": "Stage prim path for the imported robot.",
                    },
                    "fix_base": {
                        "type": "boolean",
                        "description": "Fix the base link (default True).",
                        "default": True,
                    },
                    "merge_fixed_joints": {
                        "type": "boolean",
                        "description": (
                            "Merge fixed joints. "
                            "Broken in Isaac Sim 5.1, restored in Isaac Lab v2.3.1 (default False)."
                        ),
                        "default": False,
                    },
                },
                "required": ["urdf_path", "dest_prim_path"],
                "additionalProperties": False,
            },
            handler=import_urdf,
        ),
        MCPTool(
            name="isaac_sim__search_usd",
            description=(
                "Search for USD files by name substring in the assets root directory. "
                "Walk depth is capped at 5 levels. Returns up to max_results matches."
            ),
            parameters={
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Case-insensitive substring to search for in USD file names.",
                    },
                    "asset_root": {
                        "type": "string",
                        "description": (
                            "Root directory to search (optional, defaults to Isaac Sim assets root)."
                        ),
                    },
                    "max_results": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 100,
                        "description": "Maximum number of results to return (default 25).",
                        "default": 25,
                    },
                },
                "required": ["query"],
                "additionalProperties": False,
            },
            handler=search_usd,
        ),
        MCPTool(
            name="isaac_sim__generate_3d",
            description=(
                "Generate a 3D asset from a text prompt or image URL. "
                "REQUIRES the ISAAC_MCP_GEN3D_ENDPOINT environment variable to be set. "
                "Without it, this tool returns a configuration error with instructions. "
                "This feature requires an external 3D generation service."
            ),
            parameters={
                "properties": {
                    "text_prompt": {
                        "type": "string",
                        "description": "Text description for 3D generation.",
                    },
                    "image_url": {
                        "type": "string",
                        "description": "URL to an image for image-to-3D generation.",
                    },
                    "dest_prim_path": {
                        "type": "string",
                        "description": "Stage prim path for the generated asset (default '/World/Generated').",
                        "default": "/World/Generated",
                    },
                    "position": {
                        "type": "array",
                        "items": {"type": "number"},
                        "minItems": 3,
                        "maxItems": 3,
                        "description": "Optional [x, y, z] position.",
                    },
                    "scale": {
                        "type": "array",
                        "items": {"type": "number"},
                        "minItems": 3,
                        "maxItems": 3,
                        "description": "Optional [x, y, z] scale.",
                    },
                },
                "required": [],
                "additionalProperties": False,
            },
            handler=generate_3d,
        ),
    ]
