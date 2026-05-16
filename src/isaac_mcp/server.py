"""
Isaac MCP Server entry point.

This module provides the `main()` function referenced by pyproject.toml's
`isaac-mcp-server` console-script entry point.

All logging goes to stderr. stdout is reserved exclusively for MCP JSON-RPC
messages (stdio transport). Never print() to stdout except inside the server loop.
"""

import argparse
import logging
import sys


def main() -> None:
    """
    Main entry point for the isaac-mcp-server console script.

    Starts the MCP server in stdio mode (JSON-RPC 2.0 over stdin/stdout).
    Pass --help to print usage and exit without starting the server.
    """
    parser = argparse.ArgumentParser(
        prog="isaac-mcp-server",
        description=(
            "isaac-mcp v0.1.0 — MCP server for NVIDIA Isaac Sim 6.0 + Isaac Lab v3.0.\n"
            "\n"
            "Reads JSON-RPC 2.0 messages from stdin, writes responses to stdout.\n"
            "All logging is written to stderr.\n"
            "\n"
            "Prerequisites:\n"
            "  Activate the lerobot-isaac-training pixi env first so that\n"
            "  isaacsim and isaaclab are importable:\n"
            "    cd ~/workspaces/lerobot-isaac-training && pixi shell -e full\n"
            "  Then in the same shell:\n"
            "    cd ~/workspaces/isaac-mcp && pixi run server\n"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--version",
        action="version",
        version="isaac-mcp-server 0.1.0",
    )
    # parse_known_args so the MCP client can pass extra flags without crashing
    args, _unknown = parser.parse_known_args()

    # Configure logging to stderr — NEVER stdout (reserved for JSON-RPC)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        stream=sys.stderr,
    )

    from isaac_mcp.mcp_protocol.server.server import IsaacMCPServer

    server = IsaacMCPServer()
    server.run()


if __name__ == "__main__":
    main()
