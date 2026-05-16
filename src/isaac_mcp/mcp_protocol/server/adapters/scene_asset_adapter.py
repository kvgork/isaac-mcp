"""
MCP adapter for isaac_sim__* scene and asset tools.

Registers: isaac_sim__load_usd, isaac_sim__spawn_prim, isaac_sim__despawn_prim,
           isaac_sim__set_prim_pose, isaac_sim__get_prim_pose,
           isaac_sim__list_prims, isaac_sim__get_assets_root.
"""

from __future__ import annotations

from isaac_mcp.mcp_protocol.server.mcp_tool import MCPTool
from isaac_mcp.tools.scene_asset_tools import (
    despawn_prim,
    get_assets_root,
    get_prim_pose,
    list_prims,
    load_usd,
    set_prim_pose,
    spawn_prim,
)


def get_tools() -> list[MCPTool]:
    """Return MCP tool definitions for the scene/asset namespace."""
    return [
        MCPTool(
            name="isaac_sim__load_usd",
            description=(
                "Load a USD file onto the stage at the given prim path. "
                "Accepts absolute filesystem paths or omniverse:// URLs."
            ),
            parameters={
                "properties": {
                    "usd_path": {
                        "type": "string",
                        "description": "Absolute filesystem path or omniverse:// URL to the USD file.",
                    },
                    "prim_path": {
                        "type": "string",
                        "description": "Target prim path on the stage (e.g. '/World/Robot').",
                    },
                },
                "required": ["usd_path", "prim_path"],
                "additionalProperties": False,
            },
            handler=load_usd,
        ),
        MCPTool(
            name="isaac_sim__spawn_prim",
            description=(
                "Spawn a geometric prim on the stage. "
                "Allowed types: Cube, Sphere, Cylinder, Xform."
            ),
            parameters={
                "properties": {
                    "prim_type": {
                        "type": "string",
                        "enum": ["Cube", "Sphere", "Cylinder", "Xform"],
                        "description": "Type of prim to create.",
                    },
                    "prim_path": {
                        "type": "string",
                        "description": "Target prim path (e.g. '/World/MyCube').",
                    },
                    "position": {
                        "type": "array",
                        "items": {"type": "number"},
                        "minItems": 3,
                        "maxItems": 3,
                        "description": "Optional [x, y, z] position in meters.",
                    },
                    "orientation": {
                        "type": "array",
                        "items": {"type": "number"},
                        "minItems": 4,
                        "maxItems": 4,
                        "description": "Optional [x, y, z, w] quaternion (Isaac Lab convention).",
                    },
                    "scale": {
                        "type": "array",
                        "items": {"type": "number"},
                        "minItems": 3,
                        "maxItems": 3,
                        "description": "Optional [x, y, z] scale factors.",
                    },
                },
                "required": ["prim_type", "prim_path"],
                "additionalProperties": False,
            },
            handler=spawn_prim,
        ),
        MCPTool(
            name="isaac_sim__despawn_prim",
            description="Remove a prim from the stage.",
            parameters={
                "properties": {
                    "prim_path": {
                        "type": "string",
                        "description": "Path of the prim to remove.",
                    },
                },
                "required": ["prim_path"],
                "additionalProperties": False,
            },
            handler=despawn_prim,
        ),
        MCPTool(
            name="isaac_sim__set_prim_pose",
            description="Set the world-frame pose of a prim (position + orientation).",
            parameters={
                "properties": {
                    "prim_path": {
                        "type": "string",
                        "description": "Path of the target prim.",
                    },
                    "position": {
                        "type": "array",
                        "items": {"type": "number"},
                        "minItems": 3,
                        "maxItems": 3,
                        "description": "[x, y, z] position in meters.",
                    },
                    "orientation": {
                        "type": "array",
                        "items": {"type": "number"},
                        "minItems": 4,
                        "maxItems": 4,
                        "description": "[x, y, z, w] quaternion (Isaac Lab convention).",
                    },
                },
                "required": ["prim_path", "position", "orientation"],
                "additionalProperties": False,
            },
            handler=set_prim_pose,
        ),
        MCPTool(
            name="isaac_sim__get_prim_pose",
            description="Get the world-frame pose of a prim.",
            parameters={
                "properties": {
                    "prim_path": {
                        "type": "string",
                        "description": "Path of the target prim.",
                    },
                },
                "required": ["prim_path"],
                "additionalProperties": False,
            },
            handler=get_prim_pose,
        ),
        MCPTool(
            name="isaac_sim__list_prims",
            description="List prims on the stage starting from a root path.",
            parameters={
                "properties": {
                    "root": {
                        "type": "string",
                        "description": "Root prim path (default '/World').",
                        "default": "/World",
                    },
                    "max_depth": {
                        "type": "integer",
                        "description": "Maximum recursion depth (default 3, minimum 1).",
                        "minimum": 1,
                        "default": 3,
                    },
                },
                "required": [],
                "additionalProperties": False,
            },
            handler=list_prims,
        ),
        MCPTool(
            name="isaac_sim__get_assets_root",
            description="Return the Isaac Sim assets root path (Nucleus or local cache).",
            parameters={
                "properties": {},
                "required": [],
                "additionalProperties": False,
            },
            handler=get_assets_root,
        ),
    ]
