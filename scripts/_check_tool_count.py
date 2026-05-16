"""
Helper script for verify_install.sh — validates tool count from a JSON-RPC tools/list response.

Usage:
    echo '<jsonrpc-response>' | python scripts/_check_tool_count.py <expected-count>

Exit codes:
    0  Tool count matches expected
    2  Tool count mismatch (protocol failure)
    1  Bad input / parse error (prerequisite failure)
"""

import json
import sys


def check_tool_count(response_json: str, expected: int) -> tuple[bool, int, str]:
    """
    Parse a JSON-RPC tools/list response and validate tool count.

    Args:
        response_json: Raw JSON string from the server
        expected: Expected number of tools

    Returns:
        (ok, actual_count, message)
    """
    try:
        data = json.loads(response_json)
    except json.JSONDecodeError as exc:
        return False, 0, f"JSON parse error: {exc}"

    if "error" in data:
        return False, 0, f"JSON-RPC error: {data['error']}"

    result = data.get("result", {})
    tools = result.get("tools")

    if tools is None:
        return False, 0, "Response missing 'result.tools' field"

    if not isinstance(tools, list):
        return False, 0, f"'result.tools' is not a list, got {type(tools).__name__}"

    actual = len(tools)
    if actual == expected:
        return True, actual, f"OK — {actual} tools registered"
    else:
        names = sorted(t.get("name", "?") for t in tools)
        return False, actual, (
            f"Tool count mismatch: expected {expected}, got {actual}.\n"
            f"Registered tools:\n" + "\n".join(f"  {n}" for n in names)
        )


def main() -> None:
    if len(sys.argv) != 2:
        print(f"Usage: {sys.argv[0]} <expected-count>", file=sys.stderr)
        sys.exit(1)

    try:
        expected = int(sys.argv[1])
    except ValueError:
        print(f"Error: expected-count must be an integer, got {sys.argv[1]!r}", file=sys.stderr)
        sys.exit(1)

    response_json = sys.stdin.read().strip()
    if not response_json:
        print("Error: no input on stdin", file=sys.stderr)
        sys.exit(1)

    ok, actual, message = check_tool_count(response_json, expected)

    if ok:
        print(message)
        sys.exit(0)
    else:
        print(f"FAIL: {message}", file=sys.stderr)
        sys.exit(2)


if __name__ == "__main__":
    main()
