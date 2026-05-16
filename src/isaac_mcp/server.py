# P1 STUB — to be replaced in Phase 2
"""
isaac-mcp server entry point — Phase 1 stub.

This file is a placeholder so that the `isaac-mcp-server` console-script
entry point resolves and the Phase 1 acceptance gate passes.

Phase 2 will overwrite this file with the full IsaacMCPServer implementation.
"""

import sys


def main() -> None:
    """Phase 1 stub entry point. Prints usage and exits 0."""
    print("isaac-mcp-server v0.1.0 — stub (Phase 1)", file=sys.stderr)
    print("isaac-mcp-server: Phase 2 will replace this stub with the full MCP server.")
    print("Usage: isaac-mcp-server  (reads JSON-RPC 2.0 messages on stdin, writes on stdout)")
    sys.exit(0)


if __name__ == "__main__":
    main()
