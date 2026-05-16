"""
MCP adapter for isaac_sim__* lifecycle tools.

Registers: isaac_sim__start, isaac_sim__shutdown, isaac_sim__step,
           isaac_sim__reset, isaac_sim__status.
"""

from __future__ import annotations

from isaac_mcp.mcp_protocol.server.mcp_tool import MCPTool
from isaac_mcp.tools.sim_lifecycle_tools import (
    get_sim_status,
    reset_sim,
    shutdown_sim,
    start_sim,
    step_sim,
)


def get_tools() -> list[MCPTool]:
    """Return MCP tool definitions for the sim lifecycle namespace."""
    return [
        MCPTool(
            name="isaac_sim__start",
            description=(
                "Boot the Isaac Sim SimulationApp. "
                "First boot may take 30–60 s while Isaac Sim initialises. "
                "Subsequent calls with matching settings are idempotent."
            ),
            parameters={
                "properties": {
                    "headless": {
                        "type": "boolean",
                        "description": "Run without a display window (default true).",
                        "default": True,
                    },
                    "physics_dt": {
                        "type": "number",
                        "description": "Physics time step in seconds (default 1/60 ≈ 0.01667).",
                        "exclusiveMinimum": 0,
                        "default": 0.016666666666666666,
                    },
                    "rendering_dt": {
                        "type": "number",
                        "description": "Rendering time step in seconds (default 1/60 ≈ 0.01667).",
                        "exclusiveMinimum": 0,
                        "default": 0.016666666666666666,
                    },
                },
                "required": [],
                "additionalProperties": False,
            },
            handler=start_sim,
        ),
        MCPTool(
            name="isaac_sim__shutdown",
            description=(
                "Shut down the SimulationApp. "
                "After this call the server process is terminal — restart it to run a new simulation."
            ),
            parameters={
                "properties": {},
                "required": [],
                "additionalProperties": False,
            },
            handler=shutdown_sim,
        ),
        MCPTool(
            name="isaac_sim__step",
            description="Advance the simulation by n physics ticks.",
            parameters={
                "properties": {
                    "n": {
                        "type": "integer",
                        "description": "Number of steps to advance (default 1, minimum 1).",
                        "minimum": 1,
                        "default": 1,
                    },
                    "render": {
                        "type": "boolean",
                        "description": "Whether to render each frame (default true).",
                        "default": True,
                    },
                },
                "required": [],
                "additionalProperties": False,
            },
            handler=step_sim,
        ),
        MCPTool(
            name="isaac_sim__reset",
            description="Reset the simulation world to its initial state.",
            parameters={
                "properties": {},
                "required": [],
                "additionalProperties": False,
            },
            handler=reset_sim,
        ),
        MCPTool(
            name="isaac_sim__status",
            description=(
                "Return the current simulation status: running, headless mode, "
                "physics_dt, rendering_dt, and terminal flag."
            ),
            parameters={
                "properties": {},
                "required": [],
                "additionalProperties": False,
            },
            handler=get_sim_status,
        ),
    ]
