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

# Valid light types
_VALID_LIGHT_TYPES = frozenset({"Distant", "Sphere", "Disk", "Rect", "Cylinder", "Dome"})

# Valid material types
_VALID_MATERIAL_TYPES = frozenset({"OmniPBR", "OmniGlass", "UsdPreviewSurface"})

# Valid robot types (static allowlist)
_VALID_ROBOT_TYPES = frozenset(
    {
        "franka",
        "jetbot",
        "carter",
        "g1",
        "go1",
        "unitree_h1",
        "unitree_a1",
        "ur5",
        "ur10",
        "ur10e",
        "kinova",
        "anymal_b",
        "anymal_c",
        "ridgeback_franka",
    }
)

# OmniGraph node types — allowlist to prevent script-runner nodes
_VALID_GRAPH_NODE_TYPES = frozenset(
    {
        "omni.graph.action.OnPlaybackTick",
        "omni.graph.action.OnImpulseEvent",
        "omni.graph.action.OnTick",
        "omni.graph.nodes.ConstantDouble",
        "omni.graph.nodes.ConstantFloat",
        "omni.graph.nodes.ConstantInt",
        "omni.graph.nodes.ConstantString",
        "omni.graph.nodes.ConstantToken",
        "omni.graph.nodes.Add",
        "omni.graph.nodes.Subtract",
        "omni.graph.nodes.Multiply",
        "omni.graph.nodes.Divide",
        "omni.graph.nodes.Counter",
        "omni.graph.nodes.SetPrimActive",
        "omni.graph.nodes.ReadPrimAttribute",
        "omni.graph.nodes.WritePrimAttribute",
        "omni.graph.nodes.MakeArray",
        "omni.graph.nodes.ArrayIndex",
        "omni.graph.nodes.AppendPath",
        "omni.graph.nodes.GetRelativePath",
        "isaacsim.core.nodes.ArticulationController",
        "isaacsim.core.nodes.GetPrimLocalToWorldTransform",
        "isaacsim.core.nodes.SetPrimLocalToWorldTransform",
        "isaacsim.core.nodes.IsaacReadSimulationTime",
        "isaacsim.core.nodes.IsaacSimulationGate",
        "isaacsim.ros2.bridge.ROS2PublishTransformTree",
        "isaacsim.ros2.bridge.ROS2PublishJointState",
        "isaacsim.ros2.bridge.ROS2SubscribeJointState",
        "isaacsim.ros2.bridge.ROS2Context",
        "isaacsim.ros2.bridge.ROS2PublishClock",
    }
)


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


def validate_light_type(light_type: str) -> str:
    """
    Validate a UsdLux light type.

    Args:
        light_type: Light type string. Must be one of:
            Distant, Sphere, Disk, Rect, Cylinder, Dome.

    Returns:
        The light_type unchanged if valid.

    Raises:
        IsaacMCPError: If the type is not in the allowlist (error_code=LIGHT_TYPE_INVALID).
    """
    if light_type not in _VALID_LIGHT_TYPES:
        raise IsaacMCPError(
            message=(
                f"Invalid light_type '{light_type}'. "
                f"Must be one of: {sorted(_VALID_LIGHT_TYPES)}"
            ),
            error_code=ErrorCodes.LIGHT_TYPE_INVALID,
            suggestions=[f"Use one of: {', '.join(sorted(_VALID_LIGHT_TYPES))}"],
        )
    return light_type


def validate_material_type(material_type: str) -> str:
    """
    Validate a USD material type.

    Args:
        material_type: Material type string. Must be one of:
            OmniPBR, OmniGlass, UsdPreviewSurface.

    Returns:
        The material_type unchanged if valid.

    Raises:
        IsaacMCPError: If the type is not in the allowlist (error_code=MATERIAL_TYPE_INVALID).
    """
    if material_type not in _VALID_MATERIAL_TYPES:
        raise IsaacMCPError(
            message=(
                f"Invalid material_type '{material_type}'. "
                f"Must be one of: {sorted(_VALID_MATERIAL_TYPES)}"
            ),
            error_code=ErrorCodes.MATERIAL_TYPE_INVALID,
            suggestions=[f"Use one of: {', '.join(sorted(_VALID_MATERIAL_TYPES))}"],
        )
    return material_type


def validate_robot_type(robot_type: str) -> str:
    """
    Validate a robot type against the static allowlist.

    Args:
        robot_type: Robot type string (e.g. 'franka', 'jetbot').

    Returns:
        The robot_type unchanged if valid.

    Raises:
        IsaacMCPError: If the type is not in the allowlist (error_code=ROBOT_TYPE_INVALID).
    """
    if robot_type not in _VALID_ROBOT_TYPES:
        raise IsaacMCPError(
            message=(
                f"Invalid robot_type '{robot_type}'. "
                f"Must be one of: {sorted(_VALID_ROBOT_TYPES)}"
            ),
            error_code=ErrorCodes.ROBOT_TYPE_INVALID,
            suggestions=[
                f"Use one of: {', '.join(sorted(_VALID_ROBOT_TYPES))}",
                "Call isaac_sim__list_available_robots for the full list",
            ],
        )
    return robot_type


def validate_graph_node_type(node_type: str) -> str:
    """
    Validate an OmniGraph node type against the security allowlist.

    Blocks arbitrary node types, especially script-runner nodes that could
    execute arbitrary Python (e.g. OnScriptingEvent).

    Args:
        node_type: OmniGraph node type string.

    Returns:
        The node_type unchanged if valid.

    Raises:
        IsaacMCPError: If the type is not in the allowlist (error_code=GRAPH_INVALID).
    """
    if node_type not in _VALID_GRAPH_NODE_TYPES:
        raise IsaacMCPError(
            message=(
                f"Graph node type '{node_type}' is not in the allowed list. "
                "Script-runner nodes (OnScriptingEvent, etc.) are blocked for security."
            ),
            error_code=ErrorCodes.GRAPH_INVALID,
            suggestions=[
                "Use a known OmniGraph node type from the allowlist",
                "Common types: omni.graph.action.OnPlaybackTick, "
                "isaacsim.core.nodes.ArticulationController",
            ],
        )
    return node_type


def validate_safe_file_path(path: str, param_name: str = "path") -> str:
    """
    Validate a filesystem path for safe use (no traversal, must be absolute).

    Allowlisted prefixes (M3 fix — train_log_root added):
    - $HOME
    - /tmp
    - $ISAAC_ASSETS_ROOT (env var, if set)
    - IsaacMCPSettings.train_log_root (supports custom log root outside $HOME)

    Args:
        path: Filesystem path to validate.
        param_name: Parameter name for error messages.

    Returns:
        The path unchanged if valid.

    Raises:
        IsaacMCPError: If path is unsafe (error_code=INVALID_PARAMETER).
    """
    import os  # noqa: PLC0415

    if not path:
        raise IsaacMCPError(
            message=f"Parameter '{param_name}' must not be empty",
            error_code=ErrorCodes.INVALID_PARAMETER,
            suggestions=["Provide an absolute file path"],
        )
    if not path.startswith("/"):
        raise IsaacMCPError(
            message=f"Parameter '{param_name}' must be an absolute path, got: '{path}'",
            error_code=ErrorCodes.INVALID_PARAMETER,
            suggestions=["Use an absolute path starting with '/'"],
        )
    if ".." in path:
        raise IsaacMCPError(
            message=f"Parameter '{param_name}' must not contain '..': '{path}'",
            error_code=ErrorCodes.INVALID_PARAMETER,
            suggestions=["Use a direct absolute path without parent references"],
        )

    home = os.path.expanduser("~")
    assets_root = os.environ.get("ISAAC_ASSETS_ROOT", "")
    allowed_prefixes = [home, "/tmp"]
    if assets_root:
        allowed_prefixes.append(assets_root)

    # M3: include train_log_root so checkpoint paths stored in a custom log
    # directory (outside $HOME) pass validation.
    try:
        from isaac_mcp.config import IsaacMCPSettings  # noqa: PLC0415

        train_log_root = str(IsaacMCPSettings.from_env().train_log_root)
        if train_log_root and train_log_root not in allowed_prefixes:
            allowed_prefixes.append(train_log_root)
    except Exception:
        pass  # never block on settings failure

    if not any(path.startswith(prefix) for prefix in allowed_prefixes):
        raise IsaacMCPError(
            message=(
                f"Parameter '{param_name}' path '{path}' is outside the allowed directories. "
                f"Allowed: {allowed_prefixes}"
            ),
            error_code=ErrorCodes.INVALID_PARAMETER,
            suggestions=[
                f"Place files under your home directory ({home}) or /tmp",
                "Set ISAAC_ASSETS_ROOT env var to allow additional directories",
            ],
        )
    return path
