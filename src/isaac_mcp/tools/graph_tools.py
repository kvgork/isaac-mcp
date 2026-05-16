"""
OmniGraph action graph tools (Phase 4b).

Covers: create_action_graph, edit_action_graph.

Security: node types validated against a strict allowlist.
Arbitrary script-runner node types (OnScriptingEvent etc.) are blocked.

All omni.graph imports are lazy (inside function bodies).
"""

from __future__ import annotations

from isaac_mcp.tools._bridge_helper import require_running
from isaac_mcp.utils.exceptions import IsaacMCPError
from isaac_mcp.utils.logger import get_logger
from isaac_mcp.utils.operation_result import (
    ErrorCodes,
    OperationResult,
    error_result,
    success_result,
)
from isaac_mcp.utils.validators import validate_graph_node_type, validate_prim_path

_logger = get_logger("tools.graph")


def create_action_graph(
    graph_path: str,
    nodes: list[dict],
) -> OperationResult:
    """
    Create an OmniGraph action graph with the given nodes.

    Args:
        graph_path: Stage path for the graph (must start with '/').
                    Example: "/World/ActionGraph".
        nodes: List of node definitions. Each dict:
               {"name": str, "type": str, "inputs": {key: value} (optional)}.
               Node types are validated against the security allowlist.

    Returns:
        OperationResult with graph_path and created node count.
    """
    result = require_running()
    if isinstance(result, OperationResult):
        return result

    try:
        validate_prim_path(graph_path)
    except IsaacMCPError as e:
        return error_result(e.message, error_code=e.error_code, suggestions=e.suggestions)

    if not isinstance(nodes, list) or len(nodes) == 0:
        return error_result(
            "nodes must be a non-empty list of node definitions.",
            error_code=ErrorCodes.INVALID_PARAMETER,
            suggestions=['Example: [{"name": "Tick", "type": "omni.graph.action.OnPlaybackTick"}]'],
        )

    # Validate all node types before creating anything
    for i, node in enumerate(nodes):
        node_type = node.get("type", "")
        if not node_type:
            return error_result(
                f"Node at index {i} is missing 'type' field.",
                error_code=ErrorCodes.GRAPH_INVALID,
                suggestions=[
                    "Each node must have a 'type' field with the OmniGraph node type name"
                ],
            )
        try:
            validate_graph_node_type(node_type)
        except IsaacMCPError as e:
            return error_result(e.message, error_code=e.error_code, suggestions=e.suggestions)

    try:
        import omni.graph.core as og  # noqa: PLC0415

        keys = og.Controller.Keys

        node_defs: list[tuple[str, str]] = []
        for node in nodes:
            node_name = node.get("name", f"Node_{len(node_defs)}")
            node_type = node["type"]
            node_defs.append((node_name, node_type))

        graph, created_nodes, _, _ = og.Controller.edit(
            {"graph_path": graph_path, "evaluator_name": "execution"},
            {
                keys.CREATE_NODES: node_defs,
            },
        )

        # Set inputs if specified
        for node_def, created_node in zip(nodes, created_nodes, strict=False):
            inputs = node_def.get("inputs", {})
            for input_name, input_value in inputs.items():
                try:
                    og.Controller.set(
                        og.Controller.attribute(f"{created_node.get_path()}.inputs:{input_name}"),
                        input_value,
                    )
                except Exception as e:
                    _logger.warning(f"Could not set input {input_name}: {e}")

        _logger.info(f"create_action_graph succeeded: {graph_path} with {len(created_nodes)} nodes")
        return success_result(
            {
                "graph_path": graph_path,
                "node_count": len(created_nodes),
                "nodes": [
                    {"name": n.get_path().split("/")[-1], "type": nodes[i]["type"]}
                    for i, n in enumerate(created_nodes)
                ],
            }
        )

    except IsaacMCPError as e:
        return error_result(e.message, error_code=e.error_code, suggestions=e.suggestions)
    except ImportError as e:
        return error_result(
            f"omni.graph.core is not available: {e}",
            error_code=ErrorCodes.GRAPH_INVALID,
            suggestions=["Ensure Isaac Sim is running with the OmniGraph extension enabled"],
        )
    except Exception as e:
        _logger.exception("create_action_graph failed", error=str(e))
        return error_result(
            f"Failed to create action graph: {e}", error_code=ErrorCodes.GRAPH_INVALID
        )


def edit_action_graph(
    graph_path: str,
    add_nodes: list[dict] | None = None,
    remove_nodes: list[str] | None = None,
    connect: list[list[str]] | None = None,
) -> OperationResult:
    """
    Edit an existing OmniGraph action graph.

    Args:
        graph_path: Stage path of the existing graph.
        add_nodes: List of node defs to add (same format as create_action_graph.nodes).
        remove_nodes: List of node names to remove from the graph.
        connect: List of [source_attr_path, dest_attr_path] pairs to connect.
                 Example: [["Tick.outputs:tick", "Controller.inputs:execIn"]].

    Returns:
        OperationResult with summary of changes.
    """
    result = require_running()
    if isinstance(result, OperationResult):
        return result

    if add_nodes is None:
        add_nodes = []
    if remove_nodes is None:
        remove_nodes = []
    if connect is None:
        connect = []

    try:
        validate_prim_path(graph_path)
    except IsaacMCPError as e:
        return error_result(e.message, error_code=e.error_code, suggestions=e.suggestions)

    if not add_nodes and not remove_nodes and not connect:
        return error_result(
            "At least one of add_nodes, remove_nodes, or connect must be non-empty.",
            error_code=ErrorCodes.INVALID_PARAMETER,
            suggestions=["Provide changes to apply to the graph"],
        )

    # Validate new node types
    for i, node in enumerate(add_nodes):
        node_type = node.get("type", "")
        if not node_type:
            return error_result(
                f"add_nodes[{i}] is missing 'type' field.",
                error_code=ErrorCodes.GRAPH_INVALID,
                suggestions=["Each node must have a 'type' field"],
            )
        try:
            validate_graph_node_type(node_type)
        except IsaacMCPError as e:
            return error_result(e.message, error_code=e.error_code, suggestions=e.suggestions)

    try:
        import omni.graph.core as og  # noqa: PLC0415

        keys = og.Controller.Keys
        edit_spec: dict = {}

        if add_nodes:
            node_defs = [
                (n.get("name", f"NewNode_{i}"), n["type"]) for i, n in enumerate(add_nodes)
            ]
            edit_spec[keys.CREATE_NODES] = node_defs

        if remove_nodes:
            edit_spec[keys.DELETE_NODES] = [f"{graph_path}/{name}" for name in remove_nodes]

        if connect:
            connections = []
            for pair in connect:
                if len(pair) == 2:
                    connections.append(
                        (
                            f"{graph_path}/{pair[0]}",
                            f"{graph_path}/{pair[1]}",
                        )
                    )
            if connections:
                edit_spec[keys.CONNECT] = connections

        og.Controller.edit(
            {"graph_path": graph_path, "evaluator_name": "execution"},
            edit_spec,
        )

        _logger.info(f"edit_action_graph succeeded: {graph_path}")
        return success_result(
            {
                "graph_path": graph_path,
                "nodes_added": len(add_nodes),
                "nodes_removed": len(remove_nodes),
                "connections_added": len(connect),
            }
        )

    except IsaacMCPError as e:
        return error_result(e.message, error_code=e.error_code, suggestions=e.suggestions)
    except ImportError as e:
        return error_result(
            f"omni.graph.core is not available: {e}",
            error_code=ErrorCodes.GRAPH_INVALID,
            suggestions=["Ensure Isaac Sim is running with the OmniGraph extension enabled"],
        )
    except Exception as e:
        _logger.exception("edit_action_graph failed", error=str(e))
        return error_result(
            f"Failed to edit action graph: {e}", error_code=ErrorCodes.GRAPH_INVALID
        )
