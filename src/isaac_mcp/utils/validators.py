"""
Input validators for Isaac MCP tool parameters.

All validators raise IsaacMCPError(INVALID_PARAMETER) on failure,
providing structured error messages and suggestions for agents.
"""

import math
import re

from isaac_mcp.utils.exceptions import IsaacMCPError
from isaac_mcp.utils.operation_result import ErrorCodes

# Gym task id pattern: word characters + "-" + "v" + digit(s)
# Examples: "Isaac-Cartpole-v0", "Isaac-Ant-v1"
_TASK_NAME_RE = re.compile(r"^[\w][\w-]*-v\d+$")

# Allowed omniverse:// prefix for USD paths
_OMNIVERSE_PREFIX = "omniverse://"


def validate_positive(value: float, name: str) -> float:
    """
    Validate that a numeric value is strictly positive.

    Args:
        value: The value to validate.
        name: Parameter name (used in error messages).

    Returns:
        The value unchanged if valid.

    Raises:
        IsaacMCPError: If value <= 0 (error_code=INVALID_PARAMETER).
    """
    if value <= 0:
        raise IsaacMCPError(
            message=f"Parameter '{name}' must be strictly positive, got {value}",
            error_code=ErrorCodes.INVALID_PARAMETER,
            suggestions=[
                f"Pass a positive number for '{name}'",
                f"Example: {name}=1.0",
            ],
        )
    return value


def validate_timeout(value: float, max_value: float = 300.0) -> float:
    """
    Validate that a timeout value is in (0, max_value].

    Args:
        value: Timeout in seconds.
        max_value: Maximum allowed timeout (default 300s).

    Returns:
        The value unchanged if valid.

    Raises:
        IsaacMCPError: If value <= 0 or value > max_value (error_code=INVALID_PARAMETER).
    """
    if value <= 0:
        raise IsaacMCPError(
            message=f"Timeout must be positive, got {value}",
            error_code=ErrorCodes.INVALID_PARAMETER,
            suggestions=[f"Use a timeout in (0, {max_value}] seconds"],
        )
    if value > max_value:
        raise IsaacMCPError(
            message=f"Timeout {value}s exceeds maximum allowed {max_value}s",
            error_code=ErrorCodes.INVALID_PARAMETER,
            suggestions=[
                f"Reduce timeout to at most {max_value}s",
                "If you need longer operations, split into smaller steps",
            ],
        )
    return value


def validate_prim_path(path: str) -> str:
    """
    Validate a USD prim path.

    Rules:
    - Must start with "/"
    - Must not contain ".." (path traversal)
    - Must not contain spaces
    - Must not be empty

    Args:
        path: Prim path string (e.g., "/World/Robot/Base").

    Returns:
        The path unchanged if valid.

    Raises:
        IsaacMCPError: If the path is invalid (error_code=INVALID_PARAMETER).
    """
    if not path:
        raise IsaacMCPError(
            message="Prim path must not be empty",
            error_code=ErrorCodes.INVALID_PARAMETER,
            suggestions=['Provide a valid prim path, e.g. "/World/Robot"'],
        )
    if not path.startswith("/"):
        clean = path.lstrip("/")
        raise IsaacMCPError(
            message=f"Prim path must start with '/', got '{path}'",
            error_code=ErrorCodes.INVALID_PARAMETER,
            suggestions=[f'Use an absolute prim path: "/{clean}"'],
        )
    if ".." in path:
        raise IsaacMCPError(
            message=f"Prim path must not contain '..': '{path}'",
            error_code=ErrorCodes.INVALID_PARAMETER,
            suggestions=["Use an absolute path without parent references"],
        )
    if " " in path:
        raise IsaacMCPError(
            message=f"Prim path must not contain spaces: '{path}'",
            error_code=ErrorCodes.INVALID_PARAMETER,
            suggestions=["Replace spaces with underscores in prim paths"],
        )
    return path


def validate_usd_path(path: str) -> str:
    """
    Validate a USD asset path.

    Accepts:
    - Absolute filesystem paths (must start with "/")
    - omniverse:// URLs

    Args:
        path: Asset path string.

    Returns:
        The path unchanged if valid.

    Raises:
        IsaacMCPError: If the path format is invalid (error_code=INVALID_PARAMETER).
    """
    if not path:
        raise IsaacMCPError(
            message="USD path must not be empty",
            error_code=ErrorCodes.INVALID_PARAMETER,
            suggestions=[
                "Provide an absolute filesystem path or an omniverse:// URL",
                'Example: "/home/user/assets/robot.usd"',
                'Example: "omniverse://localhost/NVIDIA/Assets/robot.usd"',
            ],
        )
    if path.startswith(_OMNIVERSE_PREFIX):
        # omniverse:// URLs are always accepted
        return path
    if not path.startswith("/"):
        raise IsaacMCPError(
            message=f"USD path must be an absolute path or omniverse:// URL, got: '{path}'",
            error_code=ErrorCodes.INVALID_PARAMETER,
            suggestions=[
                "Use an absolute filesystem path starting with '/'",
                "Or use an omniverse:// URL",
            ],
        )
    return path


def validate_quat_xyzw(q: list[float]) -> tuple[float, float, float, float]:
    """
    Validate a quaternion in XYZW format (Isaac Lab convention).

    Args:
        q: List of 4 floats [x, y, z, w].

    Returns:
        Tuple (x, y, z, w) if valid.

    Raises:
        IsaacMCPError: If not length-4 or not normalised within 1e-3 (error_code=INVALID_PARAMETER).
    """
    if len(q) != 4:
        raise IsaacMCPError(
            message=f"Quaternion must have exactly 4 elements [x, y, z, w], got {len(q)}",
            error_code=ErrorCodes.INVALID_PARAMETER,
            suggestions=["Provide quaternion as [x, y, z, w], e.g. [0.0, 0.0, 0.0, 1.0]"],
        )
    x, y, z, w = q
    norm = math.sqrt(x * x + y * y + z * z + w * w)
    if abs(norm - 1.0) > 1e-3:
        raise IsaacMCPError(
            message=(
                f"Quaternion [x={x}, y={y}, z={z}, w={w}] is not normalised (norm={norm:.6f})"
            ),
            error_code=ErrorCodes.INVALID_PARAMETER,
            suggestions=[
                "Normalise the quaternion: divide each component by the norm",
                "For identity rotation use [0.0, 0.0, 0.0, 1.0]",
            ],
        )
    return float(x), float(y), float(z), float(w)


def validate_vec3(v: list[float], name: str) -> tuple[float, float, float]:
    """
    Validate a 3D vector.

    Args:
        v: List of 3 floats [x, y, z].
        name: Parameter name (used in error messages).

    Returns:
        Tuple (x, y, z) if valid.

    Raises:
        IsaacMCPError: If not length-3 (error_code=INVALID_PARAMETER).
    """
    if len(v) != 3:
        raise IsaacMCPError(
            message=f"Parameter '{name}' must have exactly 3 elements [x, y, z], got {len(v)}",
            error_code=ErrorCodes.INVALID_PARAMETER,
            suggestions=[f"Provide '{name}' as [x, y, z], e.g. [0.0, 0.0, 0.0]"],
        )
    x, y, z = v
    return float(x), float(y), float(z)


def validate_task_name(name: str) -> str:
    """
    Validate an Isaac Lab gym task name.

    The gym task id pattern is: word characters + "-" + "v" + digit(s).
    Examples: "Isaac-Cartpole-v0", "Isaac-Ant-Direct-v1".

    Args:
        name: Task name string.

    Returns:
        The name unchanged if valid.

    Raises:
        IsaacMCPError: If the name does not match the expected pattern (error_code=INVALID_PARAMETER).
    """
    if not name:
        raise IsaacMCPError(
            message="Task name must not be empty",
            error_code=ErrorCodes.INVALID_PARAMETER,
            suggestions=[
                "Provide an Isaac Lab task name, e.g. 'Isaac-Cartpole-v0'",
                "List available tasks with isaac_lab__list_tasks",
            ],
        )
    if not _TASK_NAME_RE.match(name):
        raise IsaacMCPError(
            message=(
                f"Task name '{name}' does not match expected gym id pattern "
                "(word chars + '-v' + digit). Example: 'Isaac-Cartpole-v0'"
            ),
            error_code=ErrorCodes.INVALID_PARAMETER,
            suggestions=[
                "Use the format: <Name>-v<digit>, e.g. 'Isaac-Cartpole-v0'",
                "List valid tasks with isaac_lab__list_tasks",
            ],
        )
    return name
