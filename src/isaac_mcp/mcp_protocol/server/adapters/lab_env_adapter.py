"""
MCP adapter for isaac_lab__* environment tools.

Registers:
  isaac_lab__list_tasks
  isaac_lab__task_info
  isaac_lab__instantiate_env
  isaac_lab__env_step
  isaac_lab__env_reset
  isaac_lab__env_close
"""

from __future__ import annotations

from isaac_mcp.mcp_protocol.server.mcp_tool import MCPTool
from isaac_mcp.tools.lab_env_tools import (
    env_close,
    env_reset,
    env_step,
    instantiate_env,
    list_tasks,
    task_info,
)


def get_tools() -> list[MCPTool]:
    """Return MCP tool definitions for the lab env namespace."""
    return [
        MCPTool(
            name="isaac_lab__list_tasks",
            description=(
                "List Isaac Lab gymnasium-registered RL tasks. "
                "Filters to task ids matching 'isaaclab.*' or starting with 'Isaac-'. "
                "Requires isaac_sim__start (Isaac Lab registers tasks only after sim boot)."
            ),
            parameters={
                "properties": {
                    "filter": {
                        "type": "string",
                        "description": (
                            "Optional substring to filter task names (case-insensitive). "
                            "Leave empty to list all tasks."
                        ),
                        "default": "",
                    },
                },
                "required": [],
                "additionalProperties": False,
            },
            handler=list_tasks,
        ),
        MCPTool(
            name="isaac_lab__task_info",
            description=(
                "Return observation space, action space, and episode length for an Isaac Lab task. "
                "Briefly instantiates the env then closes it."
            ),
            parameters={
                "properties": {
                    "task": {
                        "type": "string",
                        "description": (
                            "Gymnasium task id, e.g. 'Isaac-Cartpole-v0'. "
                            "Use isaac_lab__list_tasks to discover valid ids."
                        ),
                    },
                },
                "required": ["task"],
                "additionalProperties": False,
            },
            handler=task_info,
        ),
        MCPTool(
            name="isaac_lab__instantiate_env",
            description=(
                "Instantiate an Isaac Lab gymnasium environment. "
                "Acquires the runtime lock — will fail if a training subprocess is running. "
                "Call isaac_lab__env_close when done."
            ),
            parameters={
                "properties": {
                    "task": {
                        "type": "string",
                        "description": "Gymnasium task id, e.g. 'Isaac-Cartpole-v0'.",
                    },
                    "num_envs": {
                        "type": "integer",
                        "description": "Number of parallel environments (default 4).",
                        "minimum": 1,
                        "default": 4,
                    },
                    "device": {
                        "type": "string",
                        "description": "Compute device: 'cuda:0', 'cuda:1', or 'cpu'.",
                        "default": "cuda:0",
                    },
                },
                "required": ["task"],
                "additionalProperties": False,
            },
            handler=instantiate_env,
        ),
        MCPTool(
            name="isaac_lab__env_step",
            description=(
                "Step the instantiated Isaac Lab environment once. "
                "Returns obs/reward/done summary (tensors capped at 1024 elements)."
            ),
            parameters={
                "properties": {
                    "actions": {
                        "type": "array",
                        "description": (
                            "List of action vectors, one per environment. "
                            "Shape: [num_envs, action_dim]."
                        ),
                        "items": {
                            "type": "array",
                            "items": {"type": "number"},
                        },
                    },
                },
                "required": ["actions"],
                "additionalProperties": False,
            },
            handler=env_step,
        ),
        MCPTool(
            name="isaac_lab__env_reset",
            description="Reset the instantiated Isaac Lab environment to its initial state.",
            parameters={
                "properties": {},
                "required": [],
                "additionalProperties": False,
            },
            handler=env_reset,
        ),
        MCPTool(
            name="isaac_lab__env_close",
            description=(
                "Close the instantiated Isaac Lab environment and release the runtime lock."
            ),
            parameters={
                "properties": {},
                "required": [],
                "additionalProperties": False,
            },
            handler=env_close,
        ),
    ]
