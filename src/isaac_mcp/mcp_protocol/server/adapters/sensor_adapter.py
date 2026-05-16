"""
MCP adapter for isaac_sim__* sensor tools.

Registers: isaac_sim__attach_camera, isaac_sim__read_camera,
           isaac_sim__attach_lidar, isaac_sim__read_lidar,
           isaac_sim__attach_imu, isaac_sim__read_imu.
"""

from __future__ import annotations

from isaac_mcp.mcp_protocol.server.mcp_tool import MCPTool
from isaac_mcp.tools.sensor_tools import (
    attach_camera,
    attach_imu,
    attach_lidar,
    read_camera,
    read_imu,
    read_lidar,
)


def get_tools() -> list[MCPTool]:
    """Return MCP tool definitions for the sensor namespace."""
    return [
        MCPTool(
            name="isaac_sim__attach_camera",
            description=(
                "Attach an RTX camera sensor at the given prim path. "
                "Default resolution is 640×480."
            ),
            parameters={
                "properties": {
                    "prim_path": {
                        "type": "string",
                        "description": "Stage path for the camera (e.g. '/World/Camera').",
                    },
                    "resolution": {
                        "type": "array",
                        "items": {"type": "integer"},
                        "minItems": 2,
                        "maxItems": 2,
                        "description": "[width, height] in pixels (default [640, 480]).",
                        "default": [640, 480],
                    },
                },
                "required": ["prim_path"],
                "additionalProperties": False,
            },
            handler=attach_camera,
        ),
        MCPTool(
            name="isaac_sim__read_camera",
            description=(
                "Read a frame from an attached camera sensor. "
                "Modalities: 'rgb', 'depth', 'segmentation'. "
                "Resolution ≤512×512: data returned as base64 in JSON. "
                "Resolution >512×512: data written to tmp .npy file; path returned."
            ),
            parameters={
                "properties": {
                    "prim_path": {
                        "type": "string",
                        "description": "Stage path of the camera prim.",
                    },
                    "modality": {
                        "type": "string",
                        "enum": ["rgb", "depth", "segmentation"],
                        "description": "Image modality to read.",
                    },
                },
                "required": ["prim_path", "modality"],
                "additionalProperties": False,
            },
            handler=read_camera,
        ),
        MCPTool(
            name="isaac_sim__attach_lidar",
            description="Attach an RTX lidar sensor at the given prim path.",
            parameters={
                "properties": {
                    "prim_path": {
                        "type": "string",
                        "description": "Stage path for the lidar (e.g. '/World/Lidar').",
                    },
                    "config": {
                        "type": "string",
                        "description": "Lidar configuration name (default 'Example_Rotary').",
                        "default": "Example_Rotary",
                    },
                },
                "required": ["prim_path"],
                "additionalProperties": False,
            },
            handler=attach_lidar,
        ),
        MCPTool(
            name="isaac_sim__read_lidar",
            description=(
                "Read a point cloud from an attached lidar sensor. "
                "The full point cloud is written to a tmp .npy file (too large for JSON). "
                "Returns point count, bounding box, and the tmp file path."
            ),
            parameters={
                "properties": {
                    "prim_path": {
                        "type": "string",
                        "description": "Stage path of the lidar prim.",
                    },
                },
                "required": ["prim_path"],
                "additionalProperties": False,
            },
            handler=read_lidar,
        ),
        MCPTool(
            name="isaac_sim__attach_imu",
            description="Attach a physics-based IMU sensor at the given prim path.",
            parameters={
                "properties": {
                    "prim_path": {
                        "type": "string",
                        "description": "Stage path for the IMU sensor (e.g. '/World/Robot/IMU').",
                    },
                },
                "required": ["prim_path"],
                "additionalProperties": False,
            },
            handler=attach_imu,
        ),
        MCPTool(
            name="isaac_sim__read_imu",
            description=(
                "Read linear acceleration, angular velocity, and orientation from an IMU sensor."
            ),
            parameters={
                "properties": {
                    "prim_path": {
                        "type": "string",
                        "description": "Stage path of the IMU prim.",
                    },
                },
                "required": ["prim_path"],
                "additionalProperties": False,
            },
            handler=read_imu,
        ),
    ]
