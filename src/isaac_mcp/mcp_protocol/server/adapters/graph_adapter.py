"""
MCP adapter for isaac_sim__* OmniGraph tools (Phase 4b).

Registers: isaac_sim__create_action_graph, isaac_sim__edit_action_graph.

Security: node types validated against allowlist (no script-runner nodes).
"""

from __future__ import annotations

from isaac_mcp.mcp_protocol.server.mcp_tool import MCPTool
from isaac_mcp.tools.graph_tools import create_action_graph, edit_action_graph


def get_tools() -> list[MCPTool]:
    """Return MCP tool definitions for OmniGraph tools."""
    return [
        MCPTool(
            name="isaac_sim__create_action_graph",
            description=(
                "Create an OmniGraph action graph with the given nodes. "
                "Node types are validated against a security allowlist — "
                "script-runner nodes (OnScriptingEvent etc.) are blocked."
            ),
            parameters={
                "properties": {
                    "graph_path": {
                        "type": "string",
                        "description": (
                            "Stage path for the graph (must start with '/'). "
                            "Example: '/World/ActionGraph'."
                        ),
                    },
                    "nodes": {
                        "type": "array",
                        "items": {"type": "object"},
                        "description": (
                            "List of node definitions. Each: "
                            '{"name": str, "type": str, "inputs": {key: value} (optional)}. '
                            "Example type: 'omni.graph.action.OnPlaybackTick'."
                        ),
                    },
                },
                "required": ["graph_path", "nodes"],
                "additionalProperties": False,
            },
            handler=create_action_graph,
        ),
        MCPTool(
            name="isaac_sim__edit_action_graph",
            description=(
                "Edit an existing OmniGraph action graph: add/remove nodes or add connections. "
                "Node types added are validated against the security allowlist."
            ),
            parameters={
                "properties": {
                    "graph_path": {
                        "type": "string",
                        "description": "Stage path of the existing graph.",
                    },
                    "add_nodes": {
                        "type": "array",
                        "items": {"type": "object"},
                        "description": "Node definitions to add (same format as create_action_graph).",
                        "default": [],
                    },
                    "remove_nodes": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "List of node names to remove.",
                        "default": [],
                    },
                    "connect": {
                        "type": "array",
                        "items": {
                            "type": "array",
                            "items": {"type": "string"},
                            "minItems": 2,
                            "maxItems": 2,
                        },
                        "description": (
                            "Connections to add: list of [source_attr, dest_attr] pairs. "
                            "Example: [['Tick.outputs:tick', 'Controller.inputs:execIn']]."
                        ),
                        "default": [],
                    },
                },
                "required": ["graph_path"],
                "additionalProperties": False,
            },
            handler=edit_action_graph,
        ),
    ]
