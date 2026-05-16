"""
MCP adapter for isaac_sim__* lighting tools (Phase 4b).

Registers: isaac_sim__create_light, isaac_sim__modify_light.
"""

from __future__ import annotations

from isaac_mcp.mcp_protocol.server.mcp_tool import MCPTool
from isaac_mcp.tools.lighting_tools import create_light, modify_light


def get_tools() -> list[MCPTool]:
    """Return MCP tool definitions for lighting tools."""
    return [
        MCPTool(
            name="isaac_sim__create_light",
            description=(
                "Create a USD light on the stage. "
                "Supports Distant, Sphere, Disk, Rect, Cylinder, and Dome light types."
            ),
            parameters={
                "properties": {
                    "prim_path": {
                        "type": "string",
                        "description": "Target prim path for the light (e.g. '/World/SunLight').",
                    },
                    "light_type": {
                        "type": "string",
                        "enum": ["Distant", "Sphere", "Disk", "Rect", "Cylinder", "Dome"],
                        "description": "Light type (default 'Distant').",
                        "default": "Distant",
                    },
                    "intensity": {
                        "type": "number",
                        "description": "Light intensity (default 1000.0).",
                        "default": 1000.0,
                    },
                    "color": {
                        "type": "array",
                        "items": {"type": "number"},
                        "minItems": 3,
                        "maxItems": 3,
                        "description": "Optional [r, g, b] color (default [1.0, 1.0, 1.0]).",
                    },
                    "position": {
                        "type": "array",
                        "items": {"type": "number"},
                        "minItems": 3,
                        "maxItems": 3,
                        "description": "Optional [x, y, z] position in meters.",
                    },
                },
                "required": ["prim_path"],
                "additionalProperties": False,
            },
            handler=create_light,
        ),
        MCPTool(
            name="isaac_sim__modify_light",
            description=(
                "Modify properties of an existing light prim. "
                "Partial update — only specified parameters are changed."
            ),
            parameters={
                "properties": {
                    "prim_path": {
                        "type": "string",
                        "description": "Path of the light prim to modify.",
                    },
                    "intensity": {
                        "type": "number",
                        "description": "New intensity value (optional).",
                    },
                    "color": {
                        "type": "array",
                        "items": {"type": "number"},
                        "minItems": 3,
                        "maxItems": 3,
                        "description": "New [r, g, b] color (optional).",
                    },
                    "position": {
                        "type": "array",
                        "items": {"type": "number"},
                        "minItems": 3,
                        "maxItems": 3,
                        "description": "New [x, y, z] position (optional).",
                    },
                },
                "required": ["prim_path"],
                "additionalProperties": False,
            },
            handler=modify_light,
        ),
    ]
