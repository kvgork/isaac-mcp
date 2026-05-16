"""
Isaac MCP Protocol Server.

Re-exports the core server class and MCPTool dataclass.
"""

from isaac_mcp.mcp_protocol.server.mcp_tool import MCPTool
from isaac_mcp.mcp_protocol.server.server import IsaacMCPServer

__all__ = ["IsaacMCPServer", "MCPTool"]
