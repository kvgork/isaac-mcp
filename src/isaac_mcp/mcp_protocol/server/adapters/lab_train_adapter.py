"""
MCP adapter for isaac_lab__* training subprocess tools.

Registers:
  isaac_lab__train_start
  isaac_lab__train_status
  isaac_lab__train_stop
  isaac_lab__train_list
  isaac_lab__play_start
  isaac_lab__tb_metrics
"""

from __future__ import annotations

from isaac_mcp.mcp_protocol.server.mcp_tool import MCPTool
from isaac_mcp.tools.lab_train_tools import (
    play_start,
    tb_metrics,
    train_list,
    train_start,
    train_status,
    train_stop,
)

_ALLOWED_FLAGS_DOC = (
    "--seed, --video, --video_length, --video_interval, --logger, --log_interval, "
    "--save_interval, --enable_cameras, --load_run, --load_checkpoint, "
    "--checkpoint, --resume"
)


def get_tools() -> list[MCPTool]:
    """Return MCP tool definitions for the lab training namespace."""
    return [
        MCPTool(
            name="isaac_lab__train_start",
            description=(
                "Launch an Isaac Lab train.py subprocess. "
                "Acquires the runtime lock — rejects if an in-process SimulationApp is running. "
                "Returns a job_id for use with train_status / train_stop."
            ),
            parameters={
                "properties": {
                    "task": {
                        "type": "string",
                        "description": "Gymnasium task id, e.g. 'Isaac-Cartpole-v0'.",
                    },
                    "algo": {
                        "type": "string",
                        "description": "RL algorithm.",
                        "enum": ["rsl_rl", "rl_games", "sb3", "skrl"],
                    },
                    "num_envs": {
                        "type": "integer",
                        "description": "Number of parallel environments (default 4096).",
                        "minimum": 1,
                        "default": 4096,
                    },
                    "max_iterations": {
                        "type": "integer",
                        "description": "Training iterations (default 1500).",
                        "minimum": 1,
                        "default": 1500,
                    },
                    "headless": {
                        "type": "boolean",
                        "description": "Run headless (default true).",
                        "default": True,
                    },
                    "device": {
                        "type": "string",
                        "description": (
                            "Compute device for training, e.g. 'cuda:0' or 'cpu' "
                            "(default 'cuda:0'). Must match cuda:<N> or 'cpu'."
                        ),
                        "default": "cuda:0",
                    },
                    "extra_args": {
                        "type": "array",
                        "description": (
                            "Additional CLI arguments (allowlist-filtered). "
                            f"Allowed flags: {_ALLOWED_FLAGS_DOC}"
                        ),
                        "items": {"type": "string"},
                        "default": [],
                    },
                },
                "required": ["task", "algo"],
                "additionalProperties": False,
            },
            handler=train_start,
        ),
        MCPTool(
            name="isaac_lab__train_status",
            description=(
                "Return status of a training job: running flag, returncode, log path, "
                "and latest TensorBoard metrics (iteration + reward)."
            ),
            parameters={
                "properties": {
                    "job_id": {
                        "type": "string",
                        "description": "Job identifier returned by isaac_lab__train_start.",
                    },
                },
                "required": ["job_id"],
                "additionalProperties": False,
            },
            handler=train_status,
        ),
        MCPTool(
            name="isaac_lab__train_stop",
            description=(
                "Stop a running training job. "
                "Sends SIGTERM, waits up to timeout seconds, then SIGKILL. "
                "Releases the runtime lock after stopping."
            ),
            parameters={
                "properties": {
                    "job_id": {
                        "type": "string",
                        "description": "Job identifier.",
                    },
                    "timeout": {
                        "type": "number",
                        "description": "Seconds to wait before SIGKILL (default 30).",
                        "exclusiveMinimum": 0,
                        "default": 30.0,
                    },
                },
                "required": ["job_id"],
                "additionalProperties": False,
            },
            handler=train_stop,
        ),
        MCPTool(
            name="isaac_lab__train_list",
            description="List all known training/play jobs and their current status.",
            parameters={
                "properties": {},
                "required": [],
                "additionalProperties": False,
            },
            handler=train_list,
        ),
        MCPTool(
            name="isaac_lab__play_start",
            description=(
                "Launch an Isaac Lab play.py subprocess to run a trained policy. "
                "Uses a checkpoint file for inference."
            ),
            parameters={
                "properties": {
                    "task": {
                        "type": "string",
                        "description": "Gymnasium task id, e.g. 'Isaac-Cartpole-v0'.",
                    },
                    "algo": {
                        "type": "string",
                        "description": "RL algorithm.",
                        "enum": ["rsl_rl", "rl_games", "sb3", "skrl"],
                    },
                    "checkpoint": {
                        "type": "string",
                        "description": "Path to the checkpoint file (.pt or .pth).",
                    },
                    "num_envs": {
                        "type": "integer",
                        "description": "Number of parallel environments (default 32).",
                        "minimum": 1,
                        "default": 32,
                    },
                    "headless": {
                        "type": "boolean",
                        "description": "Run headless (default true).",
                        "default": True,
                    },
                    "device": {
                        "type": "string",
                        "description": (
                            "Compute device for inference, e.g. 'cuda:0' or 'cpu' "
                            "(default 'cuda:0'). Must match cuda:<N> or 'cpu'."
                        ),
                        "default": "cuda:0",
                    },
                },
                "required": ["task", "algo", "checkpoint"],
                "additionalProperties": False,
            },
            handler=play_start,
        ),
        MCPTool(
            name="isaac_lab__tb_metrics",
            description=(
                "Read TensorBoard scalar series from a training job's log directory. "
                "Returns downsampled (step, value) pairs per tag."
            ),
            parameters={
                "properties": {
                    "job_id": {
                        "type": "string",
                        "description": "Job identifier.",
                    },
                    "tags": {
                        "type": "array",
                        "description": ("Tag names to extract. Empty list = all available tags."),
                        "items": {"type": "string"},
                        "default": [],
                    },
                    "max_points": {
                        "type": "integer",
                        "description": "Maximum data points per tag (default 200).",
                        "minimum": 1,
                        "default": 200,
                    },
                },
                "required": ["job_id"],
                "additionalProperties": False,
            },
            handler=tb_metrics,
        ),
    ]
