"""
MCP adapter for isaac_sim__* scene helper tools (Phase 4b).

Registers: isaac_sim__create_physics_scene, isaac_sim__clear_scene,
           isaac_sim__get_prim_info, isaac_sim__list_environments,
           isaac_sim__load_environment.
"""

from __future__ import annotations

from isaac_mcp.mcp_protocol.server.mcp_tool import MCPTool
from isaac_mcp.tools.scene_helpers import (
    clear_scene,
    create_physics_scene,
    get_prim_info,
    list_environments,
    load_environment,
)


def get_tools() -> list[MCPTool]:
    """Return MCP tool definitions for scene helper tools."""
    return [
        MCPTool(
            name="isaac_sim__create_physics_scene",
            description=(
                "Initialise a physics scene on the stage with configurable gravity "
                "and an optional ground plane. Optionally spawns seed objects."
            ),
            parameters={
                "properties": {
                    "scene_name": {
                        "type": "string",
                        "description": "USD prim name for the physics scene (default 'physics_scene').",
                        "default": "physics_scene",
                    },
                    "floor": {
                        "type": "boolean",
                        "description": "Whether to add a ground plane (default True).",
                        "default": True,
                    },
                    "gravity": {
                        "type": "array",
                        "items": {"type": "number"},
                        "minItems": 3,
                        "maxItems": 3,
                        "description": "[x, y, z] gravity vector (default [0, -9.81, 0]).",
                    },
                    "objects": {
                        "type": "array",
                        "items": {"type": "object"},
                        "description": (
                            "Optional list of seed objects. Each: "
                            '{"type": "Cube"|"Sphere"|"Cylinder", "prim_path": str, "position": [x,y,z]}.'
                        ),
                    },
                },
                "required": [],
                "additionalProperties": False,
            },
            handler=create_physics_scene,
        ),
        MCPTool(
            name="isaac_sim__clear_scene",
            description=(
                "Delete all children of the given root prim. "
                "Use to reset the scene without closing the simulator."
            ),
            parameters={
                "properties": {
                    "root": {
                        "type": "string",
                        "description": "Root prim path whose children will be deleted (default '/World').",
                        "default": "/World",
                    },
                    "keep_root": {
                        "type": "boolean",
                        "description": "Keep the root prim itself (default True).",
                        "default": True,
                    },
                },
                "required": [],
                "additionalProperties": False,
            },
            handler=clear_scene,
        ),
        MCPTool(
            name="isaac_sim__get_prim_info",
            description=(
                "Return detailed information about a prim: type, parent, children, "
                "and all attributes with values. Richer than isaac_sim__get_prim_pose."
            ),
            parameters={
                "properties": {
                    "prim_path": {
                        "type": "string",
                        "description": "Prim path to inspect.",
                    },
                    "include_attrs": {
                        "type": "boolean",
                        "description": "Include attributes list (default True).",
                        "default": True,
                    },
                },
                "required": ["prim_path"],
                "additionalProperties": False,
            },
            handler=get_prim_info,
        ),
        MCPTool(
            name="isaac_sim__list_environments",
            description=(
                "List built-in Isaac Sim environment USD presets available for loading. "
                "Returns {name, usd_path} for each environment."
            ),
            parameters={
                "properties": {},
                "required": [],
                "additionalProperties": False,
            },
            handler=list_environments,
        ),
        MCPTool(
            name="isaac_sim__load_environment",
            description=(
                "Load a built-in Isaac Sim environment by name. "
                "Call isaac_sim__list_environments first to see available names. "
                "Loads at /World/Environment."
            ),
            parameters={
                "properties": {
                    "name": {
                        "type": "string",
                        "description": (
                            "Environment name, e.g. 'Simple_Room', 'Warehouse', 'Hospital'. "
                            "Call isaac_sim__list_environments for the full list."
                        ),
                    },
                },
                "required": ["name"],
                "additionalProperties": False,
            },
            handler=load_environment,
        ),
    ]
