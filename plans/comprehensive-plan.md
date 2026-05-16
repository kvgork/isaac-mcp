# isaac-mcp — Comprehensive Implementation Plan

**Status:** v0.1.0 SHIPPED (2026-05-16, commit b08b9a6)
- 6 phases (+4b) complete. 58 tools. 628 unit tests + 2 integration tests. 84.26% coverage.
**Author:** project-plan-orchestrator (sessionId `20260516-091250-isaac-mcp`)
**Target dir:** `/home/koen/workspaces/isaac-mcp/`
**Reference repo (layout mirror):** `/home/koen/workspaces/gazebo-mcp/`
**Prereq workspace:** `/home/koen/workspaces/lerobot-isaac-training/` (provides Isaac Sim 6.0.0.0 + Isaac Lab via `scripts/install_isaac_lab.sh`)

---

## 0. Locked Scope & Hard Constraints

These are **hard constraints**. The executor MUST NOT exceed them. Any extension goes into Section 8 (Future Work).

| # | Constraint | Source |
|---|---|---|
| C1 | **Single MCP server**, two namespaces: `isaac_sim__*` and `isaac_lab__*`. | User-locked decision #2. |
| C2 | Tool naming: `<namespace>__<tool>` (double underscore separator). MCP accepts underscores; the double underscore is the namespace delimiter. **Locked.** | User-locked decision #2 ("Pick one and lock it."). |
| C3 | **No `execute_script` / arbitrary-Python tool.** Every tool has a narrow, typed schema. | User requirement #3. |
| C4 | **Pixi env adds only**: `mcp`, `pydantic>=2`, `pyyaml`, `numpy` (mcp/numpy interplay), and dev tools (`pytest`, `pytest-asyncio`, `pytest-mock`, `pytest-cov`, `ruff`, `black`, `mypy`). **MUST NOT** install `isaacsim` or `isaaclab` from pypi.nvidia.com. | User-locked decision #3. |
| C5 | Isaac Sim + Isaac Lab are provided by the **user's pre-activated** `lerobot-isaac-training` environment (option (b) — user runs `pixi shell -e full` in that workspace first, then runs `isaac-mcp-server`). No cross-workspace env var inheritance script. | User-locked decision §5. |
| C6 | Python **3.12** (matches `isaacsim 6.x` ABI). | User-locked decision #5. |
| C7 | Runtime headless default (`SimulationApp({"headless": True})`); GUI is an opt-in tool parameter on `isaac_sim__start`. | User-locked decision #4. |
| C8 | **MCP transport: stdio.** SSE noted as future option (Section 8), not implemented. | User requirement #4. |
| C9 | Plan covers v0.1.0 scope: the four tool categories listed in user decision #1. No replicator/SDG, no recorder manager, no MARL — those are Section 8. | User-locked decision #1. |
| C11 | **Phase 4b (upstream parity):**  tool count expanded from 18 (P3) to 46 by adding 28 new tools across 9 categories (scene helpers, objects, lighting, robots, materials, assets, graphs, sim-state). C3 still honored — no . | SessionId , phase 4b implementation. |
| C10 | **Pattern 1** (in-process Python): `SimulationApp` is imported and instantiated **inside the MCP server process**. **No TCP socket bridge**, **no Omniverse extension**. Diverges from existing `isaacsim-mcp-server` PyPI package on purpose. | Second Brain `05-Wiki/entities/isaacsim-mcp-server.md`, user locked. |

---

## 1. Architectural Overview

```
┌───────────────────────────────────────────────────────────────────┐
│  AI client (Claude Desktop / Claude Code / mcp-cli)               │
└────────────────────────┬──────────────────────────────────────────┘
                         │ stdio (JSON-RPC 2.0)
┌────────────────────────▼──────────────────────────────────────────┐
│  isaac-mcp-server  (Python 3.12 process)                          │
│  ┌─────────────────────────────────────────────────────────────┐  │
│  │  IsaacMCPServer  (mcp_protocol/server/server.py)            │  │
│  │  - dispatch: initialize / tools/list / tools/call           │  │
│  └──────────────┬──────────────────────────────────────────────┘  │
│  ┌──────────────▼──────────────┐  ┌─────────────────────────────┐ │
│  │  Adapters (MCP schema)      │  │  Adapters (MCP schema)      │ │
│  │  isaac_sim_*_adapter.py     │  │  isaac_lab_*_adapter.py     │ │
│  └──────────────┬──────────────┘  └──────────────┬──────────────┘ │
│  ┌──────────────▼──────────────────────────────────────────────┐  │
│  │  Tool functions (tools/*.py) — pure, return OperationResult │  │
│  └──────────────┬──────────────────────────────────────────────┘  │
│  ┌──────────────▼──────────────────────────────────────────────┐  │
│  │  Bridge layer (bridge/sim_app.py, bridge/lab_runtime.py)    │  │
│  │  - SimAppManager: singleton, owns SimulationApp lifecycle   │  │
│  │  - LabRuntime: gym registry + ManagerBasedRLEnv factory     │  │
│  │  - TrainerProc: subprocess wrapper for train.py / play.py   │  │
│  └──────────────┬──────────────────────────────────────────────┘  │
│  ┌──────────────▼──────────────────────────────────────────────┐  │
│  │  isaacsim.*  /  isaaclab.*  (from user's lerobot env)       │  │
│  └─────────────────────────────────────────────────────────────┘  │
└───────────────────────────────────────────────────────────────────┘
```

### Key architectural rules

- **SimulationApp singleton.** Isaac Sim's `SimulationApp` can only be instantiated **once per process**. `SimAppManager` enforces this. Once `_app` is created it lives until process exit; `isaac_sim__shutdown` calls `app.close()` and sets a "shutdown" flag — any further tool call (except `isaac_sim__start`) returns `error_code="SIM_NOT_RUNNING"`. A second `isaac_sim__start` after shutdown returns `error_code="SIM_LIFECYCLE_TERMINAL"` (must restart the server process) — this is an Isaac Sim limitation, not a bug.
- **Import ordering.** Per `isaacsim` docs, `SimulationApp(...)` must be constructed **before** any `from omni.* / isaacsim.*` import. The bridge layer enforces this: `bridge/sim_app.py` exposes `ensure_app(headless: bool) -> SimulationApp` and **all** other isaacsim imports happen lazily **after** `ensure_app` returns.
- **No async in tool handlers.** Tool functions are sync (return `OperationResult`). The MCP server reads stdin in a blocking loop (mirrors gazebo-mcp). If we ever need async, wrap with `asyncio.run` at the adapter boundary. Decision: v0.1 stays sync.
- **Subprocess for `train.py` / `play.py`.** Isaac Lab's `train.py` calls `SimulationApp` itself, which would conflict with our in-process app. So `isaac_lab__train_start` launches the standalone script as a `subprocess.Popen` child, captures stdout/stderr to a logfile, returns a job id. `isaac_lab__train_status` polls process state. `isaac_lab__train_stop` sends SIGTERM. **`isaac_sim__*` tools and the in-process `SimulationApp` are unavailable during a training run** (we document this — calling `isaac_sim__step` while a `train.py` subprocess holds Isaac Sim is undefined). Tools enforce a mutex via `bridge/runtime_lock.py`.

---

## 2. Repository Layout (frozen)

Mirrors `gazebo-mcp/` exactly where applicable. Files marked **(new)** are isaac-specific.

```
/home/koen/workspaces/isaac-mcp/
├── README.md                        # exists, will be expanded in P6
├── LICENSE                          # MIT, new in P1
├── pyproject.toml                   # P1
├── pixi.toml                        # P1 (new — gazebo-mcp uses pip-only)
├── .gitignore                       # P1
├── .pre-commit-config.yaml          # P1
├── plans/
│   └── comprehensive-plan.md        # this file
├── src/isaac_mcp/
│   ├── __init__.py                  # P1, exposes __version__
│   ├── server.py                    # P2, console-script entry: main()
│   ├── config.py                    # P2, pydantic Settings
│   ├── bridge/
│   │   ├── __init__.py              # P2
│   │   ├── sim_app.py               # P2 (new) SimulationApp lifecycle
│   │   ├── lab_runtime.py           # P4 (new) gym registry, env factory
│   │   ├── trainer_proc.py          # P4 (new) subprocess wrapper
│   │   ├── tensorboard_scraper.py   # P4 (new) reads TB event files
│   │   └── runtime_lock.py          # P2 (new) sim/training mutex
│   ├── tools/
│   │   ├── __init__.py              # P3
│   │   ├── _bridge_helper.py        # P3 (sim_app accessor, mock guard)
│   │   ├── sim_lifecycle_tools.py   # P3
│   │   ├── scene_asset_tools.py     # P3
│   │   ├── sensor_tools.py          # P3
│   │   ├── lab_env_tools.py         # P4
│   │   └── lab_train_tools.py       # P4
│   ├── mcp_protocol/
│   │   ├── __init__.py              # P2
│   │   └── server/
│   │       ├── __init__.py          # P2
│   │       ├── server.py            # P2 IsaacMCPServer class
│   │       ├── mcp_tool.py          # P2 dataclass
│   │       └── adapters/
│   │           ├── __init__.py      # P2
│   │           ├── sim_lifecycle_adapter.py  # P3
│   │           ├── scene_asset_adapter.py    # P3
│   │           ├── sensor_adapter.py         # P3
│   │           ├── lab_env_adapter.py        # P4
│   │           └── lab_train_adapter.py      # P4
│   └── utils/
│       ├── __init__.py              # P1
│       ├── operation_result.py      # P1 (copy from gazebo-mcp, rename ErrorCodes)
│       ├── exceptions.py            # P1
│       ├── logger.py                # P1 (copy from gazebo-mcp)
│       ├── validators.py            # P1
│       └── pose.py                  # P3 (new) Gf.Vec3d / quaternion helpers
├── scripts/
│   ├── verify_install.sh            # P6 (new) checks isaacsim/isaaclab importable
│   └── claude_desktop_config.example.json  # P6
├── tests/
│   ├── conftest.py                  # P1 (mocks isaacsim/isaaclab modules)
│   ├── unit/
│   │   ├── __init__.py              # P5
│   │   ├── test_operation_result.py # P1
│   │   ├── test_validators.py       # P1
│   │   ├── test_sim_lifecycle_tools.py  # P5
│   │   ├── test_scene_asset_tools.py    # P5
│   │   ├── test_sensor_tools.py         # P5
│   │   ├── test_lab_env_tools.py        # P5
│   │   ├── test_lab_train_tools.py      # P5
│   │   ├── test_adapters.py             # P5
│   │   └── test_server_dispatch.py      # P5
│   └── integration/
│       ├── __init__.py              # P5
│       ├── test_sim_smoke.py        # P5 (skipped unless ISAAC_INTEGRATION=1)
│       └── test_lab_smoke.py        # P5 (skipped unless ISAAC_INTEGRATION=1)
└── docs/
    └── ARCHITECTURE.md              # P6 (deeper than this plan)
```

---

## 3. Phase decomposition (6 phases)

Each phase lists: **deliverables**, **frozen function signatures**, **acceptance commands** (runnable shell), **est. effort**.

### Phase 1 — Repo skeleton, packaging, license, utils, CI scaffolding

**Goal:** A `pixi install` working tree with `isaac-mcp-server --help` printing usage. No Isaac imports yet.

**Files created/modified:**
- `LICENSE` (MIT, holder `Koen van Gorkom`).
- `.gitignore` (standard Python + `.pixi/`, `outputs/`, `logs/`, `*.usd~`, `__pycache__/`).
- `pyproject.toml` (frozen below).
- `pixi.toml` (frozen below).
- `.pre-commit-config.yaml` (black, ruff, mypy hooks).
- `src/isaac_mcp/__init__.py` (`__version__ = "0.1.0"`).
- `src/isaac_mcp/utils/operation_result.py` — **copy verbatim** from `/home/koen/workspaces/gazebo-mcp/src/gazebo_mcp/utils/operation_result.py`, then **replace the `ErrorCodes` class body** with isaac-specific codes (see below). Drop the `model_not_found_error` / `ros2_not_connected_error` / `gazebo_not_running_error` helpers; keep `success_result`, `error_result`, `invalid_parameter_error`, `operation_timeout_error`.
- `src/isaac_mcp/utils/exceptions.py` — base `IsaacMCPError(Exception)` with `message`, `error_code`, `suggestions` attrs.
- `src/isaac_mcp/utils/logger.py` — copy from gazebo-mcp, replace name prefix `gazebo_mcp` → `isaac_mcp`.
- `src/isaac_mcp/utils/validators.py` — frozen signatures below.
- `src/isaac_mcp/utils/__init__.py` — re-export `OperationResult`, `success_result`, `error_result`, `ErrorCodes`.
- `tests/conftest.py` — frozen below (installs `sys.modules` mocks for `isaacsim`, `omni`, `pxr`, `isaaclab`).
- `tests/unit/test_operation_result.py`, `tests/unit/test_validators.py` — smoke tests.

**Frozen `pyproject.toml`** (relevant sections):

```toml
[build-system]
requires = ["setuptools>=61.0", "wheel"]
build-backend = "setuptools.build_meta"

[project]
name = "isaac-mcp"
version = "0.1.0"
description = "Model Context Protocol server for NVIDIA Isaac Sim 6.0 + Isaac Lab v3.0"
readme = "README.md"
requires-python = ">=3.12,<3.13"
license = {text = "MIT"}
authors = [{name = "Koen van Gorkom", email = "kvgorkom@smart-robotics.nl"}]
keywords = ["mcp", "isaac-sim", "isaac-lab", "robotics", "simulation", "rl"]
classifiers = [
    "Development Status :: 3 - Alpha",
    "Programming Language :: Python :: 3.12",
    "Topic :: Scientific/Engineering :: Artificial Intelligence",
    "Topic :: Scientific/Engineering :: Robotics",
]
dependencies = [
    "mcp>=0.1.0",
    "pydantic>=2.0.0",
    "pyyaml>=6.0",
    "numpy>=1.26",  # required by sensor reads; isaacsim ships its own but we don't depend on isaacsim at install time
]

[project.optional-dependencies]
dev  = ["pytest>=7.4", "pytest-asyncio>=0.21", "pytest-cov>=4.1", "pytest-mock>=3.11", "pytest-timeout>=2.1", "black>=23.0", "ruff>=0.1", "mypy>=1.5", "pre-commit>=3.4", "types-pyyaml>=6.0"]
test = ["pytest>=7.4", "pytest-asyncio>=0.21", "pytest-cov>=4.1", "pytest-mock>=3.11", "pytest-timeout>=2.1"]

[project.scripts]
isaac-mcp-server = "isaac_mcp.server:main"

[tool.setuptools]
package-dir = {"" = "src"}
[tool.setuptools.packages.find]
where = ["src"]
include = ["isaac_mcp*"]

[tool.black]      # line-length = 100, target = py312
[tool.ruff]       # line-length = 100, target = py312, select = E,W,F,I,B,C4,UP, ignore E501,B008,C901
[tool.mypy]       # python_version = "3.12", strict-ish (same toggles as gazebo-mcp), ignore_missing_imports = true
[tool.pytest.ini_options]   # testpaths = ["tests"], asyncio_mode = "auto", strict-markers
[tool.coverage.run] source = ["src/isaac_mcp"]
```

**Frozen `pixi.toml`** (intentionally minimal — relies on user's lerobot pixi env for Isaac):

```toml
[project]
name = "isaac-mcp"
version = "0.1.0"
description = "MCP server for Isaac Sim + Isaac Lab"
authors = ["Koen van Gorkom <kvgorkom@smart-robotics.nl>"]
channels = ["conda-forge"]
platforms = ["linux-64"]

[dependencies]
python = "3.12.*"
pip = ">=24"

[pypi-dependencies]
isaac-mcp = { path = ".", editable = true }
# Note: isaacsim/isaaclab are NOT listed. User must activate
# lerobot-isaac-training pixi env first (provides them via pip).

[tasks]
server   = "isaac-mcp-server"
test     = "pytest tests/unit -q"
test-int = { cmd = "pytest tests/integration -q", env = { ISAAC_INTEGRATION = "1" } }
lint     = "ruff check src tests && black --check src tests && mypy src"
fmt      = "ruff check --fix src tests && black src tests"
verify   = "bash scripts/verify_install.sh"

[feature.dev.pypi-dependencies]
isaac-mcp = { path = ".", editable = true, extras = ["dev"] }

[environments]
default = ["dev"]
```

**Frozen `validators.py` signatures:**
```python
def validate_positive(value: float, name: str) -> float: ...        # raises IsaacMCPError(INVALID_PARAMETER)
def validate_timeout(value: float, max_value: float = 300.0) -> float: ...
def validate_prim_path(path: str) -> str: ...                       # must start with "/", no "..", no spaces
def validate_usd_path(path: str) -> str: ...                        # exists OR is omniverse:// URL OR matches asset root pattern
def validate_quat_xyzw(q: list[float]) -> tuple[float, float, float, float]: ...  # len=4, normalised within 1e-3
def validate_vec3(v: list[float], name: str) -> tuple[float, float, float]: ...
def validate_task_name(name: str) -> str: ...                       # gym id pattern: word chars + "-" + "v" + digit
```

**Frozen `ErrorCodes` (isaac-specific):**
```python
class ErrorCodes:
    # SimulationApp lifecycle
    SIM_NOT_RUNNING       = "SIM_NOT_RUNNING"
    SIM_ALREADY_RUNNING   = "SIM_ALREADY_RUNNING"
    SIM_LIFECYCLE_TERMINAL = "SIM_LIFECYCLE_TERMINAL"   # SimulationApp closed; must restart process
    SIM_IMPORT_FAILED     = "SIM_IMPORT_FAILED"         # isaacsim not importable
    SIM_BOOT_FAILED       = "SIM_BOOT_FAILED"
    # Stage / scene
    PRIM_NOT_FOUND        = "PRIM_NOT_FOUND"
    PRIM_ALREADY_EXISTS   = "PRIM_ALREADY_EXISTS"
    USD_LOAD_FAILED       = "USD_LOAD_FAILED"
    INVALID_PRIM_PATH     = "INVALID_PRIM_PATH"
    # Sensors
    SENSOR_NOT_FOUND      = "SENSOR_NOT_FOUND"
    SENSOR_TYPE_INVALID   = "SENSOR_TYPE_INVALID"
    SENSOR_READ_FAILED    = "SENSOR_READ_FAILED"
    # Isaac Lab
    LAB_IMPORT_FAILED     = "LAB_IMPORT_FAILED"
    TASK_NOT_FOUND        = "TASK_NOT_FOUND"
    ENV_INSTANTIATE_FAILED= "ENV_INSTANTIATE_FAILED"
    TRAIN_PROC_FAILED     = "TRAIN_PROC_FAILED"
    TRAIN_PROC_NOT_FOUND  = "TRAIN_PROC_NOT_FOUND"
    TB_LOG_NOT_FOUND      = "TB_LOG_NOT_FOUND"
    # Runtime mutex
    RUNTIME_LOCKED        = "RUNTIME_LOCKED"   # train.py owns Isaac Sim, in-process tools blocked
    # General
    INVALID_PARAMETER     = "INVALID_PARAMETER"
    OPERATION_TIMEOUT     = "OPERATION_TIMEOUT"
    UNKNOWN_ERROR         = "UNKNOWN_ERROR"
```

**Frozen `tests/conftest.py` (skeleton):**
```python
import sys, types, pytest

def _stub_module(name: str) -> types.ModuleType:
    m = types.ModuleType(name); sys.modules[name] = m; return m

@pytest.fixture(autouse=True, scope="session")
def _mock_isaac_modules():
    # Pre-populate sys.modules so `from isaacsim... import X` works in unit tests.
    for name in ["isaacsim", "isaacsim.core", "isaacsim.core.api",
                 "isaacsim.core.api.world", "isaacsim.core.utils",
                 "isaacsim.core.utils.stage", "isaacsim.sensors",
                 "isaacsim.sensors.rtx", "isaacsim.storage",
                 "isaacsim.storage.native", "omni", "omni.kit",
                 "omni.kit.app", "pxr", "isaaclab", "isaaclab.envs",
                 "gymnasium"]:
        _stub_module(name)
    sys.modules["isaacsim"].SimulationApp = lambda *a, **kw: types.SimpleNamespace(close=lambda: None, update=lambda: None)
    yield
```

**Acceptance gate (Phase 1):**
```bash
cd /home/koen/workspaces/isaac-mcp
pixi install                                          # exits 0
pixi run lint                                         # exits 0
pixi run test                                         # exits 0, ≥4 tests pass
pixi run server --help 2>&1 | grep -q "isaac-mcp"     # may print stub usage; just needs to not crash
python -c "import isaac_mcp; print(isaac_mcp.__version__)"  # prints 0.1.0
```

**Effort:** ~0.5 day.

---

### Phase 2 — MCP server entrypoint + SimulationApp bridge

**Goal:** `isaac-mcp-server` runs over stdio, responds to `initialize` and `tools/list` (empty list ok), and the bridge can boot/shutdown `SimulationApp` (mocked in unit tests, real in integration tests).

**Files:**
- `src/isaac_mcp/config.py` — frozen below.
- `src/isaac_mcp/server.py` — entry point.
- `src/isaac_mcp/mcp_protocol/server/server.py` — `IsaacMCPServer`.
- `src/isaac_mcp/mcp_protocol/server/mcp_tool.py` — **copy verbatim** from gazebo-mcp (`MCPTool` dataclass).
- `src/isaac_mcp/bridge/sim_app.py` — `SimAppManager` singleton.
- `src/isaac_mcp/bridge/runtime_lock.py` — `RuntimeLock` (filesystem lockfile in `/tmp/isaac-mcp.lock`).
- `src/isaac_mcp/mcp_protocol/server/adapters/__init__.py` — empty list of adapters; P3/P4 will append.

**Frozen `config.py`:**
```python
from pydantic import BaseModel, Field
from pathlib import Path

class IsaacMCPSettings(BaseModel):
    headless_default: bool = True
    physics_dt: float = Field(default=1.0/60.0, gt=0.0, le=1.0)
    rendering_dt: float = Field(default=1.0/60.0, gt=0.0, le=1.0)
    lab_workspace: Path = Field(default_factory=lambda: Path.home() / "IsaacLab")
    train_log_root: Path = Field(default_factory=lambda: Path.home() / "isaac-mcp-logs")
    lock_path: Path = Path("/tmp/isaac-mcp.lock")
    @classmethod
    def from_env(cls) -> "IsaacMCPSettings": ...   # reads ISAAC_MCP_* env vars; never crashes
```

**Frozen `bridge/sim_app.py` public API:**
```python
class SimAppManager:
    """Singleton managing the SimulationApp lifecycle. Process-wide."""
    _instance: "SimAppManager | None" = None
    def __new__(cls) -> "SimAppManager": ...
    def is_running(self) -> bool: ...
    def is_terminal(self) -> bool: ...        # True after shutdown — no further start allowed in this process
    def ensure_app(self, *, headless: bool, physics_dt: float, rendering_dt: float) -> "SimulationApp":
        """Idempotent. Raises IsaacMCPError(SIM_ALREADY_RUNNING) if running with different headless setting.
           Raises IsaacMCPError(SIM_LIFECYCLE_TERMINAL) if previously shut down.
           Imports `from isaacsim import SimulationApp` lazily."""
    def get_world(self) -> "World":
        """Returns isaacsim.core.api.world.World, creating it lazily on first call.
           Raises IsaacMCPError(SIM_NOT_RUNNING) if no app."""
    def step(self, *, render: bool = True) -> None: ...
    def reset(self) -> None: ...               # world.reset()
    def shutdown(self) -> None: ...            # app.close(); marks terminal
    @property
    def info(self) -> dict: ...                # {"running": bool, "headless": bool, "physics_dt": float, ...}

def reset_for_testing() -> None: ...           # only used by tests; resets singleton
```

**Frozen `bridge/runtime_lock.py`:**
```python
class RuntimeLock:
    def __init__(self, lock_path: Path): ...
    def acquire(self, owner: str) -> bool: ...     # owner ∈ {"in_process", "train_subprocess:<pid>"}
    def release(self, owner: str) -> None: ...
    def current_owner(self) -> str | None: ...
    def __enter__(self): ...
    def __exit__(self, *exc): ...
```

**Frozen `mcp_protocol/server/server.py` — `IsaacMCPServer`:**
- **Reuses gazebo-mcp's design verbatim**: `__init__` registers adapters; `list_tools()`, `call_tool(name, arguments)`, `_format_response`, `_format_error`, `handle_message(message)` (handles `initialize`, `tools/list`, `tools/call`, `notifications/initialized`, `ping`), `run()` (stdio loop).
- `serverInfo` = `{"name": "isaac-mcp-server", "version": "0.1.0"}`.
- `protocolVersion` = `"2024-11-05"` (same as gazebo-mcp; bump only if MCP SDK requires).
- Adapter list in `_register_tools` is empty in P2; P3/P4 append.

**Frozen `server.py` (top-level entry):** identical pattern to gazebo-mcp's `server.py` — `main()` configures logging to stderr, instantiates `IsaacMCPServer`, calls `.run()`.

**Unit tests (P2):**
- `tests/unit/test_server_dispatch.py`: feeds JSON-RPC messages, asserts responses.
- `tests/unit/test_sim_app_manager.py`: with `_mock_isaac_modules` fixture, verifies singleton, terminal state, lock interactions.

**Acceptance gate (Phase 2):**
```bash
pixi run test
# Server smoke (stdio): pipe one initialize message, expect a valid JSON-RPC response.
echo '{"jsonrpc":"2.0","id":1,"method":"initialize","params":{}}' | pixi run server | head -1 | python -c 'import sys, json; r=json.loads(sys.stdin.read()); assert r["result"]["serverInfo"]["name"]=="isaac-mcp-server"; print("OK")'
echo '{"jsonrpc":"2.0","id":2,"method":"tools/list","params":{}}' | pixi run server | head -1 | python -c 'import sys, json; r=json.loads(sys.stdin.read()); assert "tools" in r["result"]; print("OK")'
```

**Effort:** ~1 day.

---

### Phase 3 — `isaac_sim__*` tools (lifecycle, scene/asset, sensors)

**Goal:** All `isaac_sim` namespace tools implemented as `tools/*.py` (sync funcs returning `OperationResult`) plus MCP adapters. Unit-tested with mocks.

**Tool inventory (locked):**

| Tool name (MCP) | Module | Args (required only) | Notes |
|---|---|---|---|
| `isaac_sim__start` | sim_lifecycle_tools | — (optional: `headless: bool=True`, `physics_dt: float=1/60`, `rendering_dt: float=1/60`) | Boots `SimulationApp`. |
| `isaac_sim__shutdown` | sim_lifecycle_tools | — | Calls `app.close()`. Terminal. |
| `isaac_sim__step` | sim_lifecycle_tools | — (optional: `n: int=1`, `render: bool=True`) | Steps world n times. |
| `isaac_sim__reset` | sim_lifecycle_tools | — | `world.reset()`. |
| `isaac_sim__status` | sim_lifecycle_tools | — | Returns `SimAppManager.info`. |
| `isaac_sim__load_usd` | scene_asset_tools | `usd_path: str`, `prim_path: str` | Calls `isaacsim.core.utils.stage.add_reference_to_stage`. |
| `isaac_sim__spawn_prim` | scene_asset_tools | `prim_type: str` (`"Cube"\|"Sphere"\|"Cylinder"\|"Xform"`), `prim_path: str` (optional `position`, `orientation`, `scale`) | Uses `pxr.UsdGeom`. |
| `isaac_sim__despawn_prim` | scene_asset_tools | `prim_path: str` | Deletes from stage. |
| `isaac_sim__set_prim_pose` | scene_asset_tools | `prim_path: str`, `position: [x,y,z]`, `orientation: [x,y,z,w]` | Quat XYZW (Isaac Lab convention). |
| `isaac_sim__get_prim_pose` | scene_asset_tools | `prim_path: str` | Returns world-frame pose. |
| `isaac_sim__list_prims` | scene_asset_tools | — (optional: `root: str="/World"`, `max_depth: int=3`) | Returns prim tree summary. |
| `isaac_sim__get_assets_root` | scene_asset_tools | — | Calls `isaacsim.storage.native.get_assets_root_path()`. |
| `isaac_sim__attach_camera` | sensor_tools | `prim_path: str`, `resolution: [w,h]=[640,480]` | Creates `isaacsim.sensors.rtx.Camera`. |
| `isaac_sim__read_camera` | sensor_tools | `prim_path: str`, `modality: str` (`"rgb"\|"depth"\|"segmentation"`) | Returns base64-encoded PNG (rgb/seg) or `.npy` (depth). |
| `isaac_sim__attach_lidar` | sensor_tools | `prim_path: str` (optional: `config: str="Example_Rotary"`) | Uses RTX lidar. |
| `isaac_sim__read_lidar` | sensor_tools | `prim_path: str` | Returns point cloud summary (N points + bounding box; full cloud written to tmp file, path returned). |
| `isaac_sim__attach_imu` | sensor_tools | `prim_path: str` | Uses `isaacsim.sensors.physics.IMUSensor`. |
| `isaac_sim__read_imu` | sensor_tools | `prim_path: str` | Returns lin_accel, ang_vel, orientation. |

**Frozen tool function signatures** (all return `OperationResult`; all do `if not SimAppManager().is_running(): return error_result(..., SIM_NOT_RUNNING, ...)`):

```python
# tools/sim_lifecycle_tools.py
def start_sim(headless: bool = True, physics_dt: float = 1/60, rendering_dt: float = 1/60) -> OperationResult: ...
def shutdown_sim() -> OperationResult: ...
def step_sim(n: int = 1, render: bool = True) -> OperationResult: ...
def reset_sim() -> OperationResult: ...
def get_sim_status() -> OperationResult: ...

# tools/scene_asset_tools.py
def load_usd(usd_path: str, prim_path: str) -> OperationResult: ...
def spawn_prim(prim_type: str, prim_path: str,
               position: list[float] | None = None,
               orientation: list[float] | None = None,
               scale: list[float] | None = None) -> OperationResult: ...
def despawn_prim(prim_path: str) -> OperationResult: ...
def set_prim_pose(prim_path: str, position: list[float], orientation: list[float]) -> OperationResult: ...
def get_prim_pose(prim_path: str) -> OperationResult: ...
def list_prims(root: str = "/World", max_depth: int = 3) -> OperationResult: ...
def get_assets_root() -> OperationResult: ...

# tools/sensor_tools.py
def attach_camera(prim_path: str, resolution: list[int] | None = None) -> OperationResult: ...
def read_camera(prim_path: str, modality: str) -> OperationResult: ...  # modality ∈ {"rgb","depth","segmentation"}
def attach_lidar(prim_path: str, config: str = "Example_Rotary") -> OperationResult: ...
def read_lidar(prim_path: str) -> OperationResult: ...
def attach_imu(prim_path: str) -> OperationResult: ...
def read_imu(prim_path: str) -> OperationResult: ...
```

**Adapter pattern:** mirror `simulation_tools_adapter.py` exactly — one `get_tools() -> list[MCPTool]` per adapter file, registered in `IsaacMCPServer._register_tools`.

**Acceptance gate (Phase 3):**
```bash
pixi run lint
pixi run test                                                       # all unit tests pass
echo '{"jsonrpc":"2.0","id":3,"method":"tools/list","params":{}}' | pixi run server | head -1 \
  | python -c 'import sys, json; r=json.loads(sys.stdin.read()); names={t["name"] for t in r["result"]["tools"]}; assert {"isaac_sim__start","isaac_sim__shutdown","isaac_sim__step","isaac_sim__reset","isaac_sim__status","isaac_sim__load_usd","isaac_sim__spawn_prim","isaac_sim__despawn_prim","isaac_sim__set_prim_pose","isaac_sim__get_prim_pose","isaac_sim__list_prims","isaac_sim__get_assets_root","isaac_sim__attach_camera","isaac_sim__read_camera","isaac_sim__attach_lidar","isaac_sim__read_lidar","isaac_sim__attach_imu","isaac_sim__read_imu"} <= names; print("OK", len(names))'
```

**Effort:** ~2 days.

---

### Phase 4 — `isaac_lab__*` tools (env + RL training control)

**Goal:** Tools to list registered tasks, instantiate `ManagerBasedRLEnv` (read-only inspection), and drive `train.py` / `play.py` as subprocesses with TB metric scraping.

**Tool inventory (locked):**

| Tool name | Module | Args | Notes |
|---|---|---|---|
| `isaac_lab__list_tasks` | lab_env_tools | (optional: `filter: str=""`) | Walks `gymnasium.envs.registry`, filters to `isaaclab.*` and `Isaac-*` ids. **Requires** `isaac_sim__start` first (Isaac Lab tasks register only after import + sim boot). |
| `isaac_lab__task_info` | lab_env_tools | `task: str` | Returns observation/action space, num envs, episode length. Instantiates the env briefly then closes it. |
| `isaac_lab__instantiate_env` | lab_env_tools | `task: str` (optional: `num_envs: int=4`, `device: str="cuda:0"`) | Calls `gymnasium.make(task, num_envs=..., cfg=...)`. Stores handle in `LabRuntime`. |
| `isaac_lab__env_step` | lab_env_tools | `actions: list[list[float]]` | Steps the instantiated env once. Returns obs/reward/done summary (tensors → list-of-floats, capped at 1024 elems). |
| `isaac_lab__env_reset` | lab_env_tools | — | Resets the instantiated env. |
| `isaac_lab__env_close` | lab_env_tools | — | Closes env, releases runtime lock. |
| `isaac_lab__train_start` | lab_train_tools | `task: str`, `algo: str` (`"rsl_rl"\|"rl_games"\|"sb3"`) (optional: `num_envs: int=4096`, `max_iterations: int=1500`, `headless: bool=True`, `extra_args: list[str]=[]`) | Spawns `python <lab_workspace>/scripts/reinforcement_learning/<algo>/train.py --task <task> --num_envs <n> --max_iterations <i> [--headless] [extra]` as `subprocess.Popen`. Captures stdout/stderr to `train_log_root/<job_id>/{stdout,stderr}.log`. Returns `job_id` (uuid4). **Acquires runtime lock**; rejects if in-process app running. |
| `isaac_lab__train_status` | lab_train_tools | `job_id: str` | Returns `{running, returncode, log_path, latest_iteration, latest_reward}`. Uses TB scraper. |
| `isaac_lab__train_stop` | lab_train_tools | `job_id: str` (optional: `timeout: float=30.0`) | SIGTERM, wait, then SIGKILL. Releases lock. |
| `isaac_lab__train_list` | lab_train_tools | — | Lists known job ids and their state. |
| `isaac_lab__play_start` | lab_train_tools | `task: str`, `algo: str`, `checkpoint: str` (optional: `num_envs: int=32`, `headless: bool=True`) | Similar to train but uses `play.py`. |
| `isaac_lab__tb_metrics` | lab_train_tools | `job_id: str` (optional: `tags: list[str]=[]`, `max_points: int=200`) | Reads TB event file from `train_log_root/<job_id>/logs/.../events.out.tfevents.*`, returns downsampled scalar series. |

**Frozen public APIs:**

```python
# bridge/lab_runtime.py
class LabRuntime:
    def __init__(self): ...
    def list_tasks(self, filter: str = "") -> list[str]: ...                 # raises IsaacMCPError(LAB_IMPORT_FAILED)
    def get_task_info(self, task: str) -> dict: ...
    def instantiate(self, task: str, num_envs: int, device: str): ...        # stores self._env
    def step(self, actions): ...                                             # actions: list[list[float]]
    def reset(self): ...
    def close(self): ...
    @property
    def env_handle(self): ...

# bridge/trainer_proc.py
@dataclass
class TrainerJob:
    job_id: str
    pid: int
    cmd: list[str]
    log_dir: Path
    started_at: float
    proc: subprocess.Popen | None

class TrainerProc:
    def __init__(self, lab_workspace: Path, log_root: Path): ...
    def start_train(self, task: str, algo: str, num_envs: int, max_iterations: int,
                    headless: bool, extra_args: list[str]) -> TrainerJob: ...
    def start_play(self, task: str, algo: str, checkpoint: str,
                   num_envs: int, headless: bool) -> TrainerJob: ...
    def status(self, job_id: str) -> dict: ...
    def stop(self, job_id: str, timeout: float = 30.0) -> dict: ...
    def list(self) -> list[dict]: ...

# bridge/tensorboard_scraper.py
def latest_event_file(log_dir: Path) -> Path | None: ...
def scrape_scalars(event_file: Path, tags: list[str] | None = None,
                   max_points: int = 200) -> dict[str, list[tuple[int, float]]]:
    """No tensorboard dep. Uses `tensorflow.core.util.event_pb2`? NO — too heavy.
       Implementation: use the standalone `tbparse` package OR a 60-line raw record reader.
       Decision: add `tbparse>=0.0.8` to pyproject [pypi-dependencies] only if installable
       cleanly under py3.12. Otherwise inline a minimal protobuf-free reader using
       `struct` + masked crc32c. The executor picks one — preference: tbparse first."""
```

**Subprocess command template** (frozen):
```
python <lab_workspace>/scripts/reinforcement_learning/<algo>/train.py \
    --task <task> \
    --num_envs <n> \
    --max_iterations <i> \
    [--headless] \
    [extra...]
```
Per Second Brain note, Isaac Lab v3.0 deprecates `--headless`; the bridge will pass `--headless` if `headless=True` and tolerate the deprecation warning. If a future Isaac Lab version removes the flag entirely, the executor swaps to `--viz none` or env var `HEADLESS=1` per release notes — out of scope for v0.1, document in `docs/ARCHITECTURE.md`.

**Acceptance gate (Phase 4):**
```bash
pixi run lint
pixi run test                                              # all unit tests pass; subprocess paths are mocked
# Tool list includes all isaac_lab__* names:
echo '{"jsonrpc":"2.0","id":4,"method":"tools/list","params":{}}' | pixi run server | head -1 \
  | python -c 'import sys, json; r=json.loads(sys.stdin.read()); n={t["name"] for t in r["result"]["tools"]}; required={"isaac_lab__list_tasks","isaac_lab__task_info","isaac_lab__instantiate_env","isaac_lab__env_step","isaac_lab__env_reset","isaac_lab__env_close","isaac_lab__train_start","isaac_lab__train_status","isaac_lab__train_stop","isaac_lab__train_list","isaac_lab__play_start","isaac_lab__tb_metrics"}; assert required <= n, required - n; print("OK", len(n))'
```

**Effort:** ~2 days.

---


---

### Phase 4b —  upstream-parity expansion (28 new tools)

**Goal:** Achieve parity with  PyPI v0.5.2 by adding 28 new  tools across 9 categories. C3 honored throughout: no , every tool has a narrow typed schema.

**Tool inventory (28 new tools, all return ):**

| Category | Tool name | Module | Notes |
|---|---|---|---|
| Scene |  | scene_helpers | UsdPhysics.Scene + optional floor + seed objects |
| Scene |  | scene_helpers | Remove all children of root prim |
| Scene |  | scene_helpers | type_name, parent, children, attributes |
| Scene |  | scene_helpers | Static builtin environment list |
| Scene |  | scene_helpers | Validated name → USD reference on stage |
| Objects |  | robot_tools | Sdf.BatchNamespaceEdit copy |
| Lighting |  | lighting_tools | UsdLux type-validated (6 types) |
| Lighting |  | lighting_tools | Partial attribute update |
| Robots |  | robot_tools | 14-entry allowlist → resolved USD path |
| Robots |  | robot_tools | Static allowlist |
| Robots |  | robot_tools | Walk assets root, merge with static |
| Robots |  | robot_tools | ArticulationView: dof_count, joints, limits |
| Robots |  | robot_tools | Validates len==dof_count (JOINT_DIM_MISMATCH) |
| Robots |  | robot_tools | Returns current positions |
| Materials |  | material_tools | UsdShade.Material + Shader |
| Materials |  | material_tools | MaterialBindingAPI.Apply |
| Assets |  | asset_helpers | validate_safe_file_path; omni.importer.urdf |
| Assets |  | asset_helpers | Depth-capped walk (max 5), returns {name,path,size} |
| Assets |  | asset_helpers | STUB — requires ISAAC_MCP_GEN3D_ENDPOINT env var |
| Graphs |  | graph_tools | OmniGraph; node types validated against allowlist |
| Graphs |  | graph_tools | Partial update |
| Simulation |  | sim_state_tools | world.play() |
| Simulation |  | sim_state_tools | world.pause() |
| Simulation |  | sim_state_tools | world.stop() |
| Simulation |  | sim_state_tools | gravity, dt, solver iterations |
| Simulation |  | sim_state_tools | Ring buffer tail (enable_capture opt-in) |
| Simulation |  | sim_state_tools | is_playing/paused/stopped, dt, gravity, sim_time |
| Simulation |  | sim_state_tools | names, types, limits, efforts, velocities, gains |

**New files:**
- 
- 
- 
- 
- 
- 
- 
- 
- 
- 
- 
- 
- 
- 
- 
- 
- 
- 
- 
- 
- 

**Security additions (C3 compliance):**
-  — allowlist of ~60 safe OmniGraph node type strings; blocks  and all script-runner types.
-  — rejects  traversal; requires path under , , or .
-  returns  error unless  env var set.
-  ring buffer in  — opt-in via , .

**Acceptance gate (Phase 4b):**
All checks passed!
Success: no issues found in 46 source files
........................................................................ [ 13%]
........................................................................ [ 27%]
........................................................................ [ 40%]
........................................................................ [ 54%]
........................................................................ [ 67%]
........................................................................ [ 81%]
........................................................................ [ 95%]
..........................                                               [100%]
530 passed in 0.73s

**Effort:** ~1.5 days (implemented in sessionId ).

### Phase 5 — Tests (unit comprehensive, integration optional)

**Goal:** ≥80% line coverage on `src/isaac_mcp/{tools,bridge,mcp_protocol,utils}` via unit tests with mocks. Integration tests skipped unless `ISAAC_INTEGRATION=1`.

**Files:** all under `tests/` listed in §2.

**Unit test strategy:**
- Every tool function gets 2–4 tests: happy path, validation error, sim-not-running error, downstream Isaac API error.
- `tests/conftest.py` provides `mock_sim_app` fixture that patches `SimAppManager` to return a stub `World`.
- Adapter tests verify each `get_tools()` returns the expected names + schemas.
- `tests/unit/test_server_dispatch.py` end-to-end test feeding JSON-RPC messages and verifying responses.

**Integration tests (`tests/integration/`):**
- `test_sim_smoke.py`: actually imports `isaacsim`, runs `start_sim` → `step_sim` (5 steps) → `shutdown_sim`. Skipped via `pytest.importorskip("isaacsim")` plus `pytest.mark.skipif(not os.getenv("ISAAC_INTEGRATION"), ...)`.
- `test_lab_smoke.py`: lists tasks via `isaac_lab__list_tasks`, asserts at least one `"Isaac-Cartpole-*"` id is present. Skipped similarly.
- Pixi task: `pixi run test-int` (already declared in pixi.toml § P1).

**Acceptance gate (Phase 5):**
```bash
pixi run test
pixi run -- pytest tests/unit --cov=src/isaac_mcp --cov-report=term-missing -q
# Coverage threshold (assert in CI, not in pytest):
pixi run -- pytest tests/unit --cov=src/isaac_mcp --cov-fail-under=80 -q
# Integration tests only when user has Isaac env active:
# pixi shell -e full inside lerobot-isaac-training first, then:
#   cd /home/koen/workspaces/isaac-mcp && pixi run test-int
```

**Effort:** ~1.5 days.

---

### Phase 6 — Docs, install verification, example client config

**Goal:** A new user can clone, install, and connect Claude Desktop within 15 minutes.

**Files:**
- `README.md` — expand the existing stub with: overview, prerequisites, install path (the two-step lerobot-then-isaac-mcp flow per C5), `pixi run server` smoke test, tool catalogue table, security note (C3), known limitations (single SimulationApp lifecycle, runtime lock).
- `docs/ARCHITECTURE.md` — deeper dive: process model, lifecycle FSM, mutex protocol, tensorboard scraping rationale.
- `scripts/verify_install.sh` — bash script, exit-code semantics like `install_isaac_lab.sh`:
  - check `python3 -c "import isaacsim; import isaaclab"` works
  - check `isaac-mcp-server --help` works
  - send `initialize` + `tools/list` over stdio, assert `len(tools) >= 58` (46 sim + 12 lab)
  - exit 0 on success
- `scripts/claude_desktop_config.example.json` — frozen template:
  ```json
  {
    "mcpServers": {
      "isaac": {
        "command": "bash",
        "args": ["-lc", "cd /home/<user>/workspaces/lerobot-isaac-training && pixi shell -e full --as-is && cd /home/<user>/workspaces/isaac-mcp && pixi run server"]
      }
    }
  }
  ```
  Doc note: this wrapper command is necessary because Claude Desktop spawns the server with a stripped environment; sourcing the lerobot pixi env first is what makes `isaacsim`/`isaaclab` importable.
- `.github/workflows/ci.yml` (optional, only if user wants CI now — otherwise skip; not a v0.1 blocker). Listed as out-of-scope unless requested.

**Acceptance gate (Phase 6):**
```bash
bash scripts/verify_install.sh   # exits 0 inside a properly-activated lerobot env
test -f docs/ARCHITECTURE.md
test -f scripts/claude_desktop_config.example.json
grep -q "isaac_sim__" README.md && grep -q "isaac_lab__" README.md && grep -q "execute_script" README.md
# The last grep ensures the security note (C3) is documented.
```

**Effort:** ~0.5 day.

---

## 4. Security note (explicit, MUST appear in README and docs/ARCHITECTURE.md)

isaac-mcp **deliberately does not expose** any tool equivalent to `execute_script`, `eval`, `exec`, raw `omni.kit.commands.execute`, or arbitrary file-write/file-read. Every tool has a narrow, typed schema validated by pydantic-derived MCP `inputSchema`. The existing `isaacsim-mcp-server` PyPI package (v0.5.2) takes the opposite design — that is documented as an explicit divergence. Users who need that escape hatch should use the upstream package; isaac-mcp prioritises agent safety and auditability.

Defensive specifics:
- `validate_prim_path` rejects paths containing `..`, spaces, or not starting with `/`.
- `validate_usd_path` requires either (a) absolute path within `$ISAAC_ASSETS_ROOT` / `$HOME`, or (b) `omniverse://` URL, or (c) explicit user-configured allowlist directory. No `file:///etc/`.
- `isaac_lab__train_start.extra_args` is allowlist-filtered to known Isaac Lab flags (`--seed`, `--video`, `--video_length`, `--logger`, etc.); unknown flags are rejected with `INVALID_PARAMETER`.

---

## 5. Dependencies graph (phase → phase)

```
P1 ──► P2 ──► P3 ──► P5 (sim tool unit tests)
        └───► P4 ──► P5 (lab tool unit tests)
        P5 ──► P6
```

P3 and P4 can be developed in parallel after P2 lands. P5 starts incrementally — each tool ships with its own unit tests in P3/P4; P5 is the consolidation + integration pass.

---

## 6. Acceptance commands rollup (for executor self-check)

```bash
# After every phase:
pixi run lint
pixi run test

# Phase 1: see §Phase 1 gate
# Phase 2: see §Phase 2 gate
# Phase 3: see §Phase 3 gate
# Phase 4: see §Phase 4 gate
# Phase 5: coverage ≥80% line on src/isaac_mcp
# Phase 6: bash scripts/verify_install.sh inside lerobot pixi env
```

Final v0.1.0 acceptance:
```bash
cd /home/koen/workspaces/isaac-mcp
pixi run lint && pixi run test
pixi run -- pytest --cov=src/isaac_mcp --cov-fail-under=80 -q tests/unit
# In a separate shell with lerobot pixi env active:
ISAAC_INTEGRATION=1 pixi run test-int
bash scripts/verify_install.sh
```

---

## 7. Open executor decisions (small, deferred)

These are intentionally left to the executor because they are local choices that don't affect public API:

1. **TB scraper lib choice.** `tbparse` vs hand-rolled. Default: try `tbparse` first; fall back to hand-rolled if py3.12 wheel unavailable.
2. **Camera read encoding.** PNG (base64 in JSON) vs writing to tmp file and returning path. Default: ≤512x512 → base64; larger → tmp file with path returned.
3. **Lidar point cloud serialisation.** Always to tmp `.npy` file + return path; in-band JSON would be too big.
4. **Logger format.** Reuse gazebo-mcp's logger verbatim; only the name prefix differs.

---

## 8. Future Work (explicitly OUT of v0.1 scope)

- SSE / HTTP transport (currently stdio only).
- Replicator / synthetic data generation tools (`isaac_sim__replicator_*`).
- `RecorderManager` / Isaac Lab Mimic recording tools.
- Multi-MARL env support (`DirectMARLEnv`).
- `isaaclab_newton` (kit-less Newton backend) — current scope is `isaaclab_physx`.
- Pluggable viz tools (`--viz rerun|viser`) — exposed only as `extra_args` passthrough.
- Cross-process Isaac Sim via TCP (would converge on the upstream `isaacsim-mcp-server` design).
- CI workflow (`.github/workflows/ci.yml`).
- Docker image.

---

## 9. Risk register

| Risk | Likelihood | Mitigation |
|---|---|---|
| `SimulationApp` import is slow (~30s first boot) and breaks MCP client timeouts | High | `isaac_sim__start` documents the ≥30s expected duration; client config sets generous timeout. Pre-import isaacsim lazily, not at module load. |
| `isaaclab.envs` registers tasks only on import; gym registry order depends on subdir imports | Medium | `isaac_lab__list_tasks` performs `import isaaclab.envs` and walks installed packages explicitly. |
| Isaac Lab v3.0 deprecated `--headless` may break in future minor versions | Medium | Wrap subprocess invocation; on `argparse` error, retry with new flag form. Document in ARCHITECTURE.md. |
| `tbparse` py3.12 compatibility | Low | Fallback to hand-rolled reader (see §7). |
| `pixi` doesn't find conda-forge `python=3.12.*` for the user's CUDA stack | Low | Document fallback `pip install -e .` outside pixi in README. |
| Claude Desktop's stripped env breaks `isaacsim` import | High | The example config uses `bash -lc 'pixi shell ... && pixi run server'` wrapper (§Phase 6). Documented as known gotcha. |

---

## 10. Definition of Done (v0.1.0)

1. [x] All six phase acceptance gates pass.
2. [x] `pixi run lint && pixi run test` exits 0.
3. [x] Coverage ≥80% line on `src/isaac_mcp` (unit tests). (84.26%)
4. [x] `scripts/verify_install.sh` exits 0 inside an activated lerobot-isaac-training pixi env.
5. [x] `tools/list` returns exactly **58 tools** (46 `isaac_sim__*` + 12 `isaac_lab__*`) — the executor MUST assert this count in `tests/unit/test_adapters.py::test_total_tool_count_locked`. (18 P3 sim + 28 P4b sim + 12 lab)
6. [x] README documents the security stance (C3) and the activation flow (C5).
7. [x] No `execute_script`-like tool anywhere in the codebase (`grep -r "execute_script\|exec(" src/` returns nothing in tool code).

End of plan.
