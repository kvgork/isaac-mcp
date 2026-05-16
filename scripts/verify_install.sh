#!/usr/bin/env bash
# verify_install.sh — Verify isaac-mcp installation is correct.
#
# Exit codes:
#   0  All checks passed
#   1  Prerequisite missing (isaacsim/isaaclab not importable, server not found)
#   2  Protocol failure (tool count mismatch or server error)
#
# Usage:
#   bash scripts/verify_install.sh           # full check
#   bash scripts/verify_install.sh --help    # show usage
#   bash scripts/verify_install.sh --dry-run # skip isaac import check (CI use)
#
# isaac-mcp install verification script

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
EXPECTED_TOOL_COUNT=58

DRY_RUN=0

# --- Argument parsing ---
for arg in "$@"; do
    case "$arg" in
        --help|-h)
            echo "Usage: bash scripts/verify_install.sh [--dry-run]"
            echo ""
            echo "Verifies the isaac-mcp installation:"
            echo "  1. Checks that isaacsim and isaaclab are importable"
            echo "  2. Checks that isaac-mcp-server --help works"
            echo "  3. Checks that the server registers exactly $EXPECTED_TOOL_COUNT tools"
            echo ""
            echo "Options:"
            echo "  --dry-run  Skip isaacsim/isaaclab import check (for CI without GPU)"
            echo "  --help     Show this help message"
            echo ""
            echo "Exit codes:"
            echo "  0  OK — isaac-mcp install verified"
            echo "  1  Prerequisite missing"
            echo "  2  Protocol failure"
            exit 0
            ;;
        --dry-run)
            DRY_RUN=1
            ;;
        *)
            echo "Unknown argument: $arg" >&2
            echo "Run with --help for usage." >&2
            exit 1
            ;;
    esac
done

# --- Step 1: Check isaacsim + isaaclab importable ---
if [[ "$DRY_RUN" -eq 0 ]]; then
    echo "Checking isaacsim import..."
    if ! python3 -c "import isaacsim" 2>/dev/null; then
        echo "" >&2
        echo "ERROR: 'import isaacsim' failed." >&2
        echo "" >&2
        echo "Fix: activate the lerobot-isaac-training Pixi environment first:" >&2
        echo "  cd ~/workspaces/lerobot-isaac-training && pixi shell -e full" >&2
        echo "Then re-run this script." >&2
        exit 1
    fi
    echo "  isaacsim: OK"

    echo "Checking isaaclab import..."
    if ! python3 -c "import isaaclab" 2>/dev/null; then
        echo "" >&2
        echo "ERROR: 'import isaaclab' failed." >&2
        echo "" >&2
        echo "Fix: run the Isaac Lab install script:" >&2
        echo "  cd ~/workspaces/lerobot-isaac-training && bash scripts/install_isaac_lab.sh" >&2
        echo "Then re-run this script." >&2
        exit 1
    fi
    echo "  isaaclab: OK"
else
    echo "  [dry-run] Skipping isaacsim/isaaclab import checks."
fi

# --- Step 2: Check isaac-mcp-server --help ---
echo "Checking isaac-mcp-server --help..."
if ! isaac-mcp-server --help >/dev/null 2>&1; then
    echo "" >&2
    echo "ERROR: 'isaac-mcp-server --help' failed." >&2
    echo "" >&2
    echo "Fix: install isaac-mcp:" >&2
    echo "  cd ~/workspaces/isaac-mcp && pixi install" >&2
    exit 1
fi
echo "  isaac-mcp-server: OK"

# --- Step 3: Pipe initialize + tools/list, check tool count ---
echo "Checking tool count (expected: $EXPECTED_TOOL_COUNT)..."

TOOLS_LIST_REQUEST='{"jsonrpc":"2.0","id":42,"method":"tools/list","params":{}}'

# We send an initialize first, then tools/list, then close stdin.
# The server exits when stdin closes (EOF). We take the LAST line of output
# (the tools/list response — the initialize response is line 1).
RESPONSE=$(
    printf '%s\n%s\n' \
        '{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2024-11-05","clientInfo":{"name":"verify_install","version":"0.0.1"},"capabilities":{}}}' \
        "$TOOLS_LIST_REQUEST" \
    | isaac-mcp-server 2>/dev/null \
    | tail -1
)

if [[ -z "$RESPONSE" ]]; then
    echo "" >&2
    echo "ERROR: Server produced no output for tools/list request." >&2
    exit 2
fi

# Use the Python helper to validate count
CHECK_SCRIPT="$SCRIPT_DIR/_check_tool_count.py"
if [[ ! -f "$CHECK_SCRIPT" ]]; then
    echo "" >&2
    echo "ERROR: Missing helper script: $CHECK_SCRIPT" >&2
    exit 1
fi

if ! echo "$RESPONSE" | python3 "$CHECK_SCRIPT" "$EXPECTED_TOOL_COUNT"; then
    exit 2
fi

echo ""
echo "OK isaac-mcp install verified ($EXPECTED_TOOL_COUNT tools registered)"
exit 0
