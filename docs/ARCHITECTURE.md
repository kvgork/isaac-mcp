# isaac-mcp — Architecture

## Process model

`isaac-mcp-server` runs as a **single Python 3.12 process**. Communication with the AI client (Claude Desktop, mcp-cli, Claude Code) uses **stdio JSON-RPC 2.0**: the client writes newline-delimited JSON to the server's stdin; the server writes JSON responses to stdout. All logging goes to stderr. There is no asyncio — the server runs a **blocking sync loop** (`while True: line = sys.stdin.readline()`).

Isaac Sim's `SimulationApp` is instantiated **inside this process** (Pattern 1). There is no TCP socket bridge, no Omniverse extension, and no separate Isaac Sim process to connect to. This design is intentional: it eliminates the need for a running Isaac Sim instance before starting the MCP server, and avoids the security surface of a script-execution gateway.

```
AI client (Claude Desktop / mcp-cli)
       |
       | stdin / stdout  (newline-delimited JSON-RPC 2.0)
       v
isaac-mcp-server  (Python 3.12)
  |- IsaacMCPServer.run()  [blocking loop]
  |   |- handle_message()
  |       |- initialize / tools/list / tools/call
  |
  |- Tool adapters  (one per category, registered at startup)
  |- Tool functions  (tools/*.py, return OperationResult)
  |- Bridge layer
  |   |- SimAppManager   (SimulationApp singleton)
  |   |- LabRuntime      (gym registry + env factory)
  |   |- TrainerProc     (subprocess wrapper)
  |   |- RuntimeLock     (filesystem lockfile)
  |   |- TensorboardScraper
  |
  |- isaacsim.*  /  isaaclab.*  (from user's lerobot pixi env)
```

---

## Lifecycle FSM

The `SimulationApp` singleton follows a strict three-state finite state machine:

```
         isaac_sim__start
  Idle ─────────────────────► Running
                                  │
                                  │  isaac_sim__shutdown
                                  ▼
                              Terminal
```

| State | Description |
|---|---|
| `Idle` | Server just started; `SimulationApp` not yet created |
| `Running` | `SimulationApp` is alive; all `isaac_sim__*` tools available |
| `Terminal` | `SimulationApp.close()` was called; process must be restarted |

**Transitions:**
- `start` (Idle → Running): calls `SimulationApp({"headless": <headless>})`. First boot may take 30–60 s.
- `shutdown` (Running → Terminal): calls `app.close()`, sets `_shutdown_flag = True`.
- Any `isaac_sim__start` call from `Terminal` returns `error_code="SIM_LIFECYCLE_TERMINAL"`.

This is an Isaac Sim limitation (not a bug): `SimulationApp` cannot be re-instantiated in the same process after `.close()` is called.

---

## Mutex protocol

`bridge/runtime_lock.py` implements a filesystem-based mutex at `/tmp/isaac-mcp.lock` (configurable via `ISAAC_MCP_LOCK_PATH`).

**Owners:**

| Owner tag | Set by | Released by |
|---|---|---|
| `in_process` | `isaac_sim__start` | `isaac_sim__shutdown` |
| `in_process` | `isaac_lab__instantiate_env` | `isaac_lab__env_close` |
| `train_subprocess:<pid>` | `isaac_lab__train_start` | subprocess exits or `isaac_lab__train_stop` |

**Conflict behaviour:** any tool that requires the lock while another owner holds it returns `error_code="RUNTIME_LOCKED"` with a human-readable message identifying the current owner.

**Why a filesystem lock?** The lock must survive tool-call crashes. A Python in-memory flag would be invisible to the subprocess. A file lock allows both the in-process code and subprocesses to read the owner tag.

---

## Subprocess design

`isaac_lab__train_start` and `isaac_lab__play_start` use `subprocess.Popen(start_new_session=True)` to spawn Isaac Lab's standalone `train.py` / `play.py` scripts. Key design decisions:

- **`start_new_session=True`**: creates a new process group so that `killpg(getpgid(pid), SIGTERM)` terminates all children (e.g. Isaac Sim worker threads) cleanly.
- **Log capture**: stdout and stderr are redirected to `$ISAAC_MCP_TRAIN_LOG_ROOT/<job_id>/stdout.log` and `stderr.log`.
- **`train_stop` sequence**: send `SIGTERM` → wait `timeout` seconds → send `SIGKILL` to the process group as fallback.
- **Conflict avoidance**: `train_start` acquires `RuntimeLock` with owner `train_subprocess:<pid>` before spawning. If the lock is held, the call returns `RUNTIME_LOCKED` immediately.

Why subprocesses rather than in-process? Isaac Lab's `train.py` calls `SimulationApp(...)` itself. A second `SimulationApp` instantiation in the same process is undefined. Subprocesses cleanly isolate the training run.

---

## Tensorboard scraper rationale

`bridge/tensorboard_scraper.py` reads TensorBoard event files without depending on TensorFlow:

1. **Primary**: `tbparse` (pure-Python, well-maintained, no native dependencies). Used when `tbparse` is importable.
2. **Fallback**: a hand-rolled TFRecord parser (~60 lines) that reads the binary TFRecord format directly. No protobuf dependency — the scalar event structure is stable and well-documented.

Reviewers will ask why we do not depend on `tensorflow` or `tensorboard`: those packages drag in multi-GB native dependencies. The in-process MCP server must start fast and stay lean. `tbparse` is ~50 kB; the fallback adds zero dependencies.

---

## Validators + ErrorCodes catalogue

### Validators (`utils/validators.py`)

| Function | Description |
|---|---|
| `validate_positive(value, name)` | Raises `IsaacMCPError(INVALID_PARAMETER)` if `value <= 0` |
| `validate_timeout(value, max_value=300.0)` | Clamps and validates a timeout value |
| `validate_prim_path(path)` | Must start with `/`, no `..`, no spaces |
| `validate_usd_path(path)` | Must exist on disk, or be an `omniverse://` URL, or match asset root |
| `validate_quat_xyzw(q)` | Must be length 4, normalised within 1e-3 |
| `validate_vec3(v, name)` | Must be length 3 |
| `validate_task_name(name)` | Must match Isaac Lab gym ID pattern: `word+-+v\d` |

### ErrorCodes (`utils/operation_result.py`)

| Code | Description |
|---|---|
| `SIM_NOT_RUNNING` | Tool requires `SimulationApp` but it is not started |
| `SIM_ALREADY_RUNNING` | `isaac_sim__start` called while sim is already running |
| `SIM_LIFECYCLE_TERMINAL` | `SimulationApp` was shut down; server process must be restarted |
| `SIM_IMPORT_FAILED` | `isaacsim` is not importable (lerobot env not activated) |
| `SIM_BOOT_FAILED` | `SimulationApp(...)` raised during construction |
| `PRIM_NOT_FOUND` | USD prim path does not exist on stage |
| `PRIM_ALREADY_EXISTS` | Target prim path already occupied |
| `USD_LOAD_FAILED` | Failed to load a USD file |
| `INVALID_PRIM_PATH` | Prim path fails format validation |
| `SENSOR_NOT_FOUND` | No sensor attached at the given prim path |
| `SENSOR_TYPE_INVALID` | Unrecognised sensor type string |
| `SENSOR_READ_FAILED` | Sensor read produced no data |
| `LAB_IMPORT_FAILED` | `isaaclab` is not importable |
| `TASK_NOT_FOUND` | Gymnasium task ID not registered |
| `ENV_INSTANTIATE_FAILED` | `gym.make(task)` raised an exception |
| `TRAIN_PROC_FAILED` | Subprocess launch failed |
| `TRAIN_PROC_NOT_FOUND` | Job ID not found in the job registry |
| `TB_LOG_NOT_FOUND` | No TensorBoard event files in the job's log directory |
| `RUNTIME_LOCKED` | `RuntimeLock` held by another owner (training subprocess or in-process sim) |
| `LIGHT_TYPE_INVALID` | Unrecognised USD light type string |
| `MATERIAL_TYPE_INVALID` | Unrecognised USD material type string |
| `ROBOT_TYPE_INVALID` | Robot type not in the built-in library |
| `URDF_IMPORT_FAILED` | `omni.importer.urdf` import raised an exception |
| `GRAPH_INVALID` | OmniGraph operation failed (bad node type, bad connection) |
| `JOINT_DIM_MISMATCH` | `positions` length does not match robot DOF count |
| `PHYSICS_PARAMS_INVALID` | Physics parameter value out of range |
| `INVALID_PARAMETER` | Generic parameter validation failure |
| `OPERATION_TIMEOUT` | Tool exceeded its timeout |
| `UNKNOWN_ERROR` | Unexpected exception (see server logs) |

---

## MCP protocol notes

- **Protocol version**: `"2024-11-05"` (returned in `initialize` response).
- **Server name**: `"isaac-mcp-server"`, version `"0.1.0"`.
- **Transport**: stdio — newline-delimited JSON-RPC 2.0. EOF on stdin terminates the server loop cleanly.
- **Tool registration**: at startup, `IsaacMCPServer._register_tools()` iterates `ADAPTERS` (a list of `get_tools()` callables, one per tool category). Each adapter returns `list[MCPTool]` dataclasses. Tools are stored in a `dict[str, MCPTool]` keyed by name.
- **No asyncio**: all tool handlers are synchronous. The server reads one request at a time from stdin. If async is needed in future, wrap with `asyncio.run` at the adapter boundary.
- **Notifications**: `notifications/initialized` (client acknowledgment) returns `None` — no response written to stdout.

---

## Future work

(From plan §8 — not in v0.1.0 scope)

- SSE transport option (for web-based MCP clients).
- Replicator / Synthetic Data Generation tools (`isaac_sim__replicator_*`).
- Recorder Manager tools (`isaac_sim__recorder_*`).
- Multi-agent RL (MARL) support.
- Hot-reload of USD layers without sim restart.
- Streaming sensor data (camera/lidar) via MCP resources.
- Windows support (currently Linux-only due to Pixi + Isaac Sim constraints).
