"""
Isaac MCP Tool Adapters.

ADAPTERS is a list of get_tools() callables. The server's _register_tools()
iterates this list, calling each callable to retrieve list[MCPTool].

P3 adapters (isaac_sim__* tools) are registered here.
P4 appends isaac_lab__* adapters at the bottom of this file.
P4b appends 28 new isaac_sim__* adapters (upstream parity expansion).
"""

ADAPTERS: list = []

# --- Phase 3: isaac_sim__* adapters (18 tools) ---
from .scene_asset_adapter import get_tools as _scene_asset_tools  # noqa: E402
from .sensor_adapter import get_tools as _sensor_tools  # noqa: E402
from .sim_lifecycle_adapter import get_tools as _sim_lifecycle_tools  # noqa: E402

ADAPTERS.extend([_sim_lifecycle_tools, _scene_asset_tools, _sensor_tools])

# --- Phase 4: isaac_lab__* adapters (12 tools) ---
from .lab_env_adapter import get_tools as _lab_env_tools  # noqa: E402
from .lab_train_adapter import get_tools as _lab_train_tools  # noqa: E402

ADAPTERS.extend([_lab_env_tools, _lab_train_tools])

# --- Phase 4b: upstream-parity isaac_sim__* expansion (28 new tools) ---
from .asset_helpers_adapter import get_tools as _asset_helpers_tools  # noqa: E402
from .graph_adapter import get_tools as _graph_tools  # noqa: E402
from .lighting_adapter import get_tools as _lighting_tools  # noqa: E402
from .material_adapter import get_tools as _material_tools  # noqa: E402
from .robot_adapter import get_tools as _robot_tools  # noqa: E402
from .scene_helpers_adapter import get_tools as _scene_helpers_tools  # noqa: E402
from .sim_state_adapter import get_tools as _sim_state_tools  # noqa: E402

ADAPTERS.extend(
    [
        _scene_helpers_tools,  # 5 tools
        _lighting_tools,  # 2 tools
        _robot_tools,  # 7 tools (includes clone_prim)
        _material_tools,  # 2 tools
        _asset_helpers_tools,  # 3 tools
        _graph_tools,  # 2 tools
        _sim_state_tools,  # 7 tools
    ]
)
