"""
MCP adapter for isaac_sim__* robot and objects tools (Phase 4b).

Registers: isaac_sim__clone_prim, isaac_sim__create_robot,
           isaac_sim__list_available_robots, isaac_sim__refresh_robot_library,
           isaac_sim__get_robot_info, isaac_sim__set_joint_positions,
           isaac_sim__get_joint_positions.
"""

from __future__ import annotations

from isaac_mcp.mcp_protocol.server.mcp_tool import MCPTool
from isaac_mcp.tools.robot_tools import (
    clone_prim,
    create_robot,
    get_joint_positions,
    get_robot_info,
    list_available_robots,
    refresh_robot_library,
    set_joint_positions,
)

_ROBOT_ALLOWLIST = sorted(
    [
        "franka",
        "jetbot",
        "carter",
        "g1",
        "go1",
        "unitree_h1",
        "unitree_a1",
        "ur5",
        "ur10",
        "ur10e",
        "kinova",
        "anymal_b",
        "anymal_c",
        "ridgeback_franka",
    ]
)


def get_tools() -> list[MCPTool]:
    """Return MCP tool definitions for robot and objects tools."""
    return [
        MCPTool(
            name="isaac_sim__clone_prim",
            description=(
                "Duplicate a prim on the stage using USD SdfLayer CopySpec. "
                "Optionally set a new position and orientation for the clone."
            ),
            parameters={
                "properties": {
                    "source_prim_path": {
                        "type": "string",
                        "description": "Path of the prim to duplicate.",
                    },
                    "dest_prim_path": {
                        "type": "string",
                        "description": "Path for the new (cloned) prim.",
                    },
                    "position": {
                        "type": "array",
                        "items": {"type": "number"},
                        "minItems": 3,
                        "maxItems": 3,
                        "description": "Optional [x, y, z] position for the clone.",
                    },
                    "orientation": {
                        "type": "array",
                        "items": {"type": "number"},
                        "minItems": 4,
                        "maxItems": 4,
                        "description": "Optional [x, y, z, w] quaternion for the clone.",
                    },
                },
                "required": ["source_prim_path", "dest_prim_path"],
                "additionalProperties": False,
            },
            handler=clone_prim,
        ),
        MCPTool(
            name="isaac_sim__create_robot",
            description=(
                "Spawn a robot on the stage using a built-in USD asset. "
                f"Supported types: {', '.join(_ROBOT_ALLOWLIST)}. "
                "Call isaac_sim__list_available_robots for the full list."
            ),
            parameters={
                "properties": {
                    "robot_type": {
                        "type": "string",
                        "enum": _ROBOT_ALLOWLIST,
                        "description": "Robot type from the allowlist (e.g. 'franka').",
                    },
                    "prim_path": {
                        "type": "string",
                        "description": "Stage prim path for the robot (e.g. '/World/Franka').",
                    },
                    "position": {
                        "type": "array",
                        "items": {"type": "number"},
                        "minItems": 3,
                        "maxItems": 3,
                        "description": "Optional [x, y, z] spawn position (default [0, 0, 0]).",
                    },
                },
                "required": ["robot_type", "prim_path"],
                "additionalProperties": False,
            },
            handler=create_robot,
        ),
        MCPTool(
            name="isaac_sim__list_available_robots",
            description=(
                "Return the list of robot types available for spawn via isaac_sim__create_robot. "
                "Returns the static allowlist."
            ),
            parameters={
                "properties": {},
                "required": [],
                "additionalProperties": False,
            },
            handler=list_available_robots,
        ),
        MCPTool(
            name="isaac_sim__refresh_robot_library",
            description=(
                "Re-walk the assets root and refresh the robot library cache. "
                "Falls back to the static allowlist if assets root is unreachable. "
                "Caches result for subsequent calls."
            ),
            parameters={
                "properties": {},
                "required": [],
                "additionalProperties": False,
            },
            handler=refresh_robot_library,
        ),
        MCPTool(
            name="isaac_sim__get_robot_info",
            description=(
                "Return articulation information for a robot prim: "
                "DOF count, joint names, joint limits, body count and names."
            ),
            parameters={
                "properties": {
                    "prim_path": {
                        "type": "string",
                        "description": "Path of the robot articulation prim.",
                    },
                },
                "required": ["prim_path"],
                "additionalProperties": False,
            },
            handler=get_robot_info,
        ),
        MCPTool(
            name="isaac_sim__set_joint_positions",
            description=(
                "Set joint positions for an articulated robot. "
                "Length of positions must match the robot DOF count."
            ),
            parameters={
                "properties": {
                    "prim_path": {
                        "type": "string",
                        "description": "Path of the robot articulation prim.",
                    },
                    "positions": {
                        "type": "array",
                        "items": {"type": "number"},
                        "description": "Joint position values in radians, one per DOF.",
                    },
                },
                "required": ["prim_path", "positions"],
                "additionalProperties": False,
            },
            handler=set_joint_positions,
        ),
        MCPTool(
            name="isaac_sim__get_joint_positions",
            description="Return current joint positions (radians) for an articulated robot.",
            parameters={
                "properties": {
                    "prim_path": {
                        "type": "string",
                        "description": "Path of the robot articulation prim.",
                    },
                },
                "required": ["prim_path"],
                "additionalProperties": False,
            },
            handler=get_joint_positions,
        ),
    ]
