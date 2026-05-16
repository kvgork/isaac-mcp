"""
Isaac MCP Tool Adapters.

ADAPTERS is a list of get_tools() callables. The server's _register_tools()
iterates this list, calling each callable to retrieve list[MCPTool].

P3 adapters (isaac_sim__* tools) are registered here.
P4 appends isaac_lab__* adapters at the bottom of this file.
"""

ADAPTERS: list = []

# --- Phase 3: isaac_sim__* adapters ---
from .scene_asset_adapter import get_tools as _scene_asset_tools  # noqa: E402
from .sensor_adapter import get_tools as _sensor_tools  # noqa: E402
from .sim_lifecycle_adapter import get_tools as _sim_lifecycle_tools  # noqa: E402

ADAPTERS.extend([_sim_lifecycle_tools, _scene_asset_tools, _sensor_tools])

# --- Phase 4: isaac_lab__* adapters ---
from .lab_env_adapter import get_tools as _lab_env_tools  # noqa: E402
from .lab_train_adapter import get_tools as _lab_train_tools  # noqa: E402

ADAPTERS.extend([_lab_env_tools, _lab_train_tools])
