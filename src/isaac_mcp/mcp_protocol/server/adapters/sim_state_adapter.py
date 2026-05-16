"""
MCP adapter for isaac_sim__* simulation state tools (Phase 4b).

Registers: isaac_sim__play, isaac_sim__pause, isaac_sim__stop,
           isaac_sim__set_physics_params, isaac_sim__get_isaac_logs,
           isaac_sim__get_physics_state, isaac_sim__get_joint_config.
"""

from __future__ import annotations

from isaac_mcp.mcp_protocol.server.mcp_tool import MCPTool
from isaac_mcp.tools.sim_state_tools import (
    get_isaac_logs,
    get_joint_config,
    get_physics_state,
    pause,
    play,
    set_physics_params,
    stop,
)


def get_tools() -> list[MCPTool]:
    """Return MCP tool definitions for simulation state tools."""
    return [
        MCPTool(
            name="isaac_sim__play",
            description=(
                "Start (or resume) physics simulation. "
                "Equivalent to pressing Play in the Isaac Sim UI. "
                "Distinct from isaac_sim__step — play runs continuously."
            ),
            parameters={
                "properties": {},
                "required": [],
                "additionalProperties": False,
            },
            handler=play,
        ),
        MCPTool(
            name="isaac_sim__pause",
            description="Pause physics simulation without resetting state.",
            parameters={
                "properties": {},
                "required": [],
                "additionalProperties": False,
            },
            handler=pause,
        ),
        MCPTool(
            name="isaac_sim__stop",
            description=(
                "Stop physics simulation and reset to initial state. "
                "Distinct from isaac_sim__shutdown — the SimulationApp remains alive "
                "and scene content is preserved."
            ),
            parameters={
                "properties": {},
                "required": [],
                "additionalProperties": False,
            },
            handler=stop,
        ),
        MCPTool(
            name="isaac_sim__set_physics_params",
            description=(
                "Update physics simulation parameters. "
                "At least one parameter must be specified. "
                "Changes take effect on the next physics step."
            ),
            parameters={
                "properties": {
                    "gravity": {
                        "type": "array",
                        "items": {"type": "number"},
                        "minItems": 3,
                        "maxItems": 3,
                        "description": "Gravity vector [x, y, z] in m/s^2 (e.g. [0, -9.81, 0]).",
                    },
                    "dt": {
                        "type": "number",
                        "exclusiveMinimum": 0,
                        "description": "Physics time step in seconds (e.g. 0.01667 for 60Hz).",
                    },
                    "solver_position_iterations": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 255,
                        "description": "Position solver iteration count (1-255).",
                    },
                    "solver_velocity_iterations": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 255,
                        "description": "Velocity solver iteration count (1-255).",
                    },
                },
                "required": [],
                "additionalProperties": False,
            },
            handler=set_physics_params,
        ),
        MCPTool(
            name="isaac_sim__get_isaac_logs",
            description=(
                "Return recent log entries from the Isaac MCP in-memory ring buffer. "
                "Enables capture on first call. Buffer holds up to 2000 lines."
            ),
            parameters={
                "properties": {
                    "level": {
                        "type": "string",
                        "enum": ["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"],
                        "description": "Minimum log level to include (default 'INFO').",
                        "default": "INFO",
                    },
                    "max_lines": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 2000,
                        "description": "Maximum number of log lines to return (default 100).",
                        "default": 100,
                    },
                },
                "required": [],
                "additionalProperties": False,
            },
            handler=get_isaac_logs,
        ),
        MCPTool(
            name="isaac_sim__get_physics_state",
            description=(
                "Return the current physics simulation state: "
                "is_playing, is_paused, is_stopped, physics_dt, rendering_dt, gravity, sim_time."
            ),
            parameters={
                "properties": {},
                "required": [],
                "additionalProperties": False,
            },
            handler=get_physics_state,
        ),
        MCPTool(
            name="isaac_sim__get_joint_config",
            description=(
                "Return detailed joint configuration for an articulated robot: "
                "joint names, types, limits, max efforts/velocities, stiffness and damping."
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
            handler=get_joint_config,
        ),
    ]
