"""
Unit tests for IsaacMCPServer JSON-RPC dispatch.

Feeds JSON-RPC messages via handle_message() and asserts responses.
Also tests the stdio loop via monkeypatching stdin/stdout.
"""

from __future__ import annotations

import io
import json
from unittest.mock import patch

import pytest

from isaac_mcp.mcp_protocol.server.server import IsaacMCPServer


@pytest.fixture()
def server() -> IsaacMCPServer:
    """Fresh IsaacMCPServer instance for each test."""
    return IsaacMCPServer()


# ---------------------------------------------------------------------------
# initialize
# ---------------------------------------------------------------------------


class TestInitialize:
    def test_initialize_returns_server_info(self, server: IsaacMCPServer) -> None:
        msg = {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}}
        resp = server.handle_message(msg)
        assert resp is not None
        assert resp["jsonrpc"] == "2.0"
        assert resp["id"] == 1
        result = resp["result"]
        assert result["serverInfo"]["name"] == "isaac-mcp-server"
        assert result["serverInfo"]["version"] == "0.1.0"

    def test_initialize_protocol_version(self, server: IsaacMCPServer) -> None:
        msg = {"jsonrpc": "2.0", "id": 2, "method": "initialize", "params": {}}
        resp = server.handle_message(msg)
        assert resp["result"]["protocolVersion"] == "2024-11-05"

    def test_initialize_capabilities_has_tools(self, server: IsaacMCPServer) -> None:
        msg = {"jsonrpc": "2.0", "id": 3, "method": "initialize", "params": {}}
        resp = server.handle_message(msg)
        assert "tools" in resp["result"]["capabilities"]


# ---------------------------------------------------------------------------
# tools/list
# ---------------------------------------------------------------------------


class TestToolsList:
    def test_tools_list_returns_30_tools(self, server: IsaacMCPServer) -> None:
        """P3+P4: tools/list returns exactly 30 tools (18 sim + 12 lab)."""
        msg = {"jsonrpc": "2.0", "id": 4, "method": "tools/list", "params": {}}
        resp = server.handle_message(msg)
        tools = resp["result"]["tools"]
        assert len(tools) == 30

    def test_tools_list_id_echoed(self, server: IsaacMCPServer) -> None:
        msg = {"jsonrpc": "2.0", "id": 99, "method": "tools/list", "params": {}}
        resp = server.handle_message(msg)
        assert resp["id"] == 99

    def test_tools_list_jsonrpc_field(self, server: IsaacMCPServer) -> None:
        msg = {"jsonrpc": "2.0", "id": 5, "method": "tools/list", "params": {}}
        resp = server.handle_message(msg)
        assert resp["jsonrpc"] == "2.0"

    def test_tools_list_has_isaac_sim_and_lab_namespaces(self, server: IsaacMCPServer) -> None:
        """Tools include both isaac_sim__ and isaac_lab__ namespaces."""
        msg = {"jsonrpc": "2.0", "id": 6, "method": "tools/list", "params": {}}
        resp = server.handle_message(msg)
        names = [t["name"] for t in resp["result"]["tools"]]
        sim_tools = [n for n in names if n.startswith("isaac_sim__")]
        lab_tools = [n for n in names if n.startswith("isaac_lab__")]
        assert len(sim_tools) == 18
        assert len(lab_tools) == 12


# ---------------------------------------------------------------------------
# tools/call — unknown tool
# ---------------------------------------------------------------------------


class TestToolsCall:
    def test_unknown_tool_returns_error(self, server: IsaacMCPServer) -> None:
        msg = {
            "jsonrpc": "2.0",
            "id": 6,
            "method": "tools/call",
            "params": {"name": "nonexistent_tool", "arguments": {}},
        }
        resp = server.handle_message(msg)
        # The server catches the ValueError from call_tool and returns a formatted error
        assert resp is not None
        assert resp["jsonrpc"] == "2.0"
        assert resp["id"] == 6
        # Should be an error response (either JSON-RPC error or isError content)
        has_error = "error" in resp or ("result" in resp and resp["result"].get("isError") is True)
        assert has_error

    def test_unknown_tool_response_has_id(self, server: IsaacMCPServer) -> None:
        msg = {
            "jsonrpc": "2.0",
            "id": 7,
            "method": "tools/call",
            "params": {"name": "bad_tool", "arguments": {}},
        }
        resp = server.handle_message(msg)
        assert resp["id"] == 7


# ---------------------------------------------------------------------------
# ping
# ---------------------------------------------------------------------------


class TestPing:
    def test_ping_returns_empty_result(self, server: IsaacMCPServer) -> None:
        msg = {"jsonrpc": "2.0", "id": 8, "method": "ping", "params": {}}
        resp = server.handle_message(msg)
        assert resp["result"] == {}

    def test_ping_id_echoed(self, server: IsaacMCPServer) -> None:
        msg = {"jsonrpc": "2.0", "id": 42, "method": "ping", "params": {}}
        resp = server.handle_message(msg)
        assert resp["id"] == 42


# ---------------------------------------------------------------------------
# notifications/initialized
# ---------------------------------------------------------------------------


class TestNotifications:
    def test_notifications_initialized_returns_none(self, server: IsaacMCPServer) -> None:
        msg = {"jsonrpc": "2.0", "method": "notifications/initialized", "params": {}}
        resp = server.handle_message(msg)
        assert resp is None


# ---------------------------------------------------------------------------
# Unknown method
# ---------------------------------------------------------------------------


class TestUnknownMethod:
    def test_unknown_method_returns_method_not_found(self, server: IsaacMCPServer) -> None:
        msg = {"jsonrpc": "2.0", "id": 9, "method": "does/not/exist", "params": {}}
        resp = server.handle_message(msg)
        assert "error" in resp
        assert resp["error"]["code"] == -32601

    def test_unknown_method_preserves_id(self, server: IsaacMCPServer) -> None:
        msg = {"jsonrpc": "2.0", "id": 55, "method": "unknown_method", "params": {}}
        resp = server.handle_message(msg)
        assert resp["id"] == 55


# ---------------------------------------------------------------------------
# Stdio loop
# ---------------------------------------------------------------------------


class TestStdioLoop:
    def test_run_exits_on_eof(self, server: IsaacMCPServer) -> None:
        """run() should return cleanly when stdin hits EOF."""
        fake_stdin = io.StringIO("")  # immediate EOF
        captured_out = io.StringIO()
        with patch("sys.stdin", fake_stdin), patch("sys.stdout", captured_out):
            server.run()  # must not hang or raise

    def test_run_handles_single_message(self, server: IsaacMCPServer) -> None:
        """run() writes one JSON response for one valid input line."""
        msg = json.dumps({"jsonrpc": "2.0", "id": 1, "method": "ping", "params": {}})
        fake_stdin = io.StringIO(msg + "\n")
        captured_out = io.StringIO()
        with patch("sys.stdin", fake_stdin), patch("sys.stdout", captured_out):
            server.run()
        output = captured_out.getvalue().strip()
        assert output, "Expected at least one line of output"
        response = json.loads(output)
        assert response["result"] == {}

    def test_run_handles_invalid_json(self, server: IsaacMCPServer) -> None:
        """run() writes a parse-error response on invalid JSON and continues."""
        fake_stdin = io.StringIO("NOT_VALID_JSON\n")
        captured_out = io.StringIO()
        with patch("sys.stdin", fake_stdin), patch("sys.stdout", captured_out):
            server.run()
        output = captured_out.getvalue().strip()
        response = json.loads(output)
        assert response["error"]["code"] == -32700

    def test_run_skips_blank_lines(self, server: IsaacMCPServer) -> None:
        """run() ignores blank lines without error."""
        fake_stdin = io.StringIO("\n\n\n")
        captured_out = io.StringIO()
        with patch("sys.stdin", fake_stdin), patch("sys.stdout", captured_out):
            server.run()
        assert captured_out.getvalue() == ""
