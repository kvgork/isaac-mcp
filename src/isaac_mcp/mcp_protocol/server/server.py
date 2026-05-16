"""
Isaac MCP Server.

Model Context Protocol server that exposes Isaac Sim and Isaac Lab control tools
to AI assistants. Provides tools across two namespaces:
- isaac_sim__*: SimulationApp lifecycle, scene/asset management, sensors
- isaac_lab__*: RL environment management, training control, metrics

Architecture:
- Main server implements MCP protocol (JSON-RPC 2.0 over stdio)
- Adapters convert tool functions to MCP tool definitions
- Tools call through to Isaac Sim / Isaac Lab via the bridge layer

Transport: stdio (JSON-RPC 2.0). No asyncio — blocking sync loop.

References:
- MCP Specification: https://modelcontextprotocol.io/
"""

import json
import sys
from typing import Any

from isaac_mcp.mcp_protocol.server.adapters import ADAPTERS
from isaac_mcp.mcp_protocol.server.mcp_tool import MCPTool
from isaac_mcp.utils import OperationResult
from isaac_mcp.utils.logger import get_logger

_logger = get_logger("mcp_server")


class IsaacMCPServer:
    """
    MCP Server for Isaac Sim + Isaac Lab control.

    Exposes Isaac operations as MCP tools via JSON-RPC 2.0 over stdio.
    Supports tools across two namespaces: isaac_sim__* and isaac_lab__*.

    ADAPTERS is a list of callables — each callable is a `get_tools()` function
    that returns a list[MCPTool]. P4 appends further adapters.
    """

    def __init__(self) -> None:
        """Initialize MCP server with all tool adapters."""
        self.tools: dict[str, MCPTool] = {}
        self._register_tools()
        _logger.info(f"Isaac MCP Server initialized with {len(self.tools)} tools")

    def _register_tools(self) -> None:
        """Register all tools from adapters.

        ADAPTERS is a list of get_tools() callables. Each returns list[MCPTool].
        """
        for get_tools_fn in ADAPTERS:
            adapter_tools = get_tools_fn()
            for tool in adapter_tools:
                self.tools[tool.name] = tool
                _logger.debug(f"Registered tool: {tool.name}")

        _logger.info(f"Registered {len(self.tools)} MCP tools total")

    def list_tools(self) -> list[dict[str, Any]]:
        """
        List all available tools.

        Returns MCP-compliant tool list for discovery.
        """
        return [tool.to_dict() for tool in self.tools.values()]

    def call_tool(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        """
        Call a tool by name with arguments.

        Args:
            name: Tool name (e.g. "isaac_sim__start")
            arguments: Tool arguments validated against schema

        Returns:
            MCP-compliant response dict
        """
        if name not in self.tools:
            available = ", ".join(sorted(self.tools.keys())) if self.tools else "(none registered)"
            raise ValueError(f"Tool '{name}' not found. Available tools: {available}")

        tool = self.tools[name]

        try:
            op_result: OperationResult = tool.handler(**arguments)
            return self._format_response(op_result)
        except Exception as exc:
            _logger.exception(f"Error calling tool {name}", error=str(exc))
            return self._format_error(str(exc))

    def _format_response(self, result: OperationResult) -> dict[str, Any]:
        """Format OperationResult as MCP response."""
        result_dict = {
            "success": result.success,
            "data": result.data,
            "error": result.error,
            "error_code": result.error_code,
            "suggestions": result.suggestions,
        }
        return {
            "content": [
                {
                    "type": "text",
                    "text": json.dumps(result_dict, indent=2),
                }
            ],
            "isError": not result.success,
        }

    def _format_error(self, error_message: str) -> dict[str, Any]:
        """Format an unexpected exception as MCP response."""
        error_dict = {
            "success": False,
            "data": None,
            "error": error_message,
            "error_code": "INTERNAL_ERROR",
            "suggestions": [
                "Check tool arguments",
                "Verify Isaac Sim is running (call isaac_sim__start first)",
                "Check server logs on stderr",
            ],
        }
        return {
            "content": [
                {
                    "type": "text",
                    "text": json.dumps(error_dict, indent=2),
                }
            ],
            "isError": True,
        }

    def handle_message(self, message: dict[str, Any]) -> dict[str, Any] | None:
        """
        Handle an MCP protocol message (JSON-RPC 2.0).

        Supports: initialize, tools/list, tools/call, notifications/initialized, ping.

        Returns None for notification messages (no response expected).
        """
        method = message.get("method")
        params = message.get("params", {})
        msg_id = message.get("id")

        try:
            if method == "initialize":
                return {
                    "jsonrpc": "2.0",
                    "id": msg_id,
                    "result": {
                        "protocolVersion": "2024-11-05",
                        "capabilities": {
                            "tools": {},
                        },
                        "serverInfo": {
                            "name": "isaac-mcp-server",
                            "version": "0.1.0",
                        },
                    },
                }

            elif method == "tools/list":
                tools_list = self.list_tools()
                return {
                    "jsonrpc": "2.0",
                    "id": msg_id,
                    "result": {"tools": tools_list},
                }

            elif method == "tools/call":
                tool_name = params.get("name")
                arguments = params.get("arguments", {})
                call_result = self.call_tool(tool_name, arguments)
                return {
                    "jsonrpc": "2.0",
                    "id": msg_id,
                    "result": call_result,
                }

            elif method == "notifications/initialized":
                # Client acknowledgment — no response for notifications
                return None

            elif method == "ping":
                return {
                    "jsonrpc": "2.0",
                    "id": msg_id,
                    "result": {},
                }

            else:
                return {
                    "jsonrpc": "2.0",
                    "id": msg_id,
                    "error": {
                        "code": -32601,
                        "message": f"Method not found: {method}",
                    },
                }

        except Exception as exc:
            _logger.exception(f"Error handling message method={method}", error=str(exc))
            return {
                "jsonrpc": "2.0",
                "id": msg_id,
                "error": {
                    "code": -32603,
                    "message": str(exc),
                },
            }

    def run(self) -> None:
        """
        Run MCP server over stdio (JSON-RPC 2.0).

        Reads newline-delimited JSON from stdin, writes JSON responses to stdout.
        All logging goes to stderr. Exits cleanly on EOF (stdin closed).
        """
        _logger.info("Starting Isaac MCP Server on stdio")

        try:
            while True:
                line = sys.stdin.readline()
                if not line:
                    # EOF — client disconnected
                    _logger.info("stdin EOF — shutting down")
                    break

                if not line.strip():
                    continue

                try:
                    message = json.loads(line)
                    response = self.handle_message(message)
                    if response is not None:
                        print(json.dumps(response), flush=True)

                except json.JSONDecodeError as exc:
                    _logger.error("Invalid JSON received", error=str(exc))
                    error_response = {
                        "jsonrpc": "2.0",
                        "id": None,
                        "error": {
                            "code": -32700,
                            "message": "Parse error",
                        },
                    }
                    print(json.dumps(error_response), flush=True)

        except KeyboardInterrupt:
            _logger.info("Server stopped by user (KeyboardInterrupt)")

        except Exception as exc:
            _logger.exception("Fatal server error", error=str(exc))
            raise
