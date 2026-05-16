# isaac-mcp

MCP server for NVIDIA Isaac Sim 6.0 + Isaac Lab v3.0 — Pixi-installable, 58 tools across 9 categories, zero arbitrary-code-execution surface.

---

## What this is

- **In-process `SimulationApp`**: the MCP server boots Isaac Sim inside its own Python process (Pattern 1). No TCP socket bridge, no Omniverse extension, no extra services to launch.
- **Narrow typed tools**: every one of the 58 tools has a strict JSON schema. There is no `execute_script` / `eval` escape hatch — the server surface is fixed.
- **Optional Isaac Lab RL training subprocess driver**: `isaac_lab__train_start` / `train_stop` / `train_status` spawn Isaac Lab's `train.py` as a managed subprocess, capture logs, and expose TensorBoard metrics — without conflicting with the in-process `SimulationApp`.

---

## Why not the upstream `isaacsim-mcp-server`?

| Dimension | **This server (isaac-mcp)** | [isaacsim-mcp-server](https://pypi.org/project/isaacsim-mcp-server/) (upstream) |
|---|---|---|
| Architecture | Pattern 1: in-process Python, stdio JSON-RPC 2.0 | Pattern 2: TCP socket + Omniverse extension — requires a running Isaac Sim instance to connect to |
| Isaac Sim version | 6.0.0.0 | 5.1 |
| Isaac Lab support | v3.0 (train, play, env management, TensorBoard metrics) | Not included |
| Arbitrary code execution | **None** — no `execute_script`, no `eval` | Exposes `execute_script` (arbitrary Python in the sim process) |
| Extra services to launch | None | Omniverse extension must be loaded in a running Isaac Sim |

---

## Prerequisites

- **GPU**: RTX-class GPU with RT Cores required by Isaac Sim (A100/H100 are **not** supported — Isaac Sim requires display-capable RTX cards; see [Isaac Sim release notes](https://docs.isaacsim.omniverse.nvidia.com/latest/installation/requirements.html)).
- **OS**: Ubuntu 22.04 or 24.04.
- **NVIDIA driver**: ≥ 580.
- **Python**: 3.12 (matches Isaac Sim 6.x ABI).
- **Prerequisite workspace**: `~/workspaces/lerobot-isaac-training/` must be present and Isaac Lab installed via its `scripts/install_isaac_lab.sh`. This workspace provides `isaacsim` and `isaaclab` — they are **not** installed from PyPI by this package.

---

## Install (3 steps)

```bash
# 1. Activate the lerobot-isaac-training Pixi environment (provides isaacsim + isaaclab)
cd ~/workspaces/lerobot-isaac-training && pixi shell -e full

# 2. One-time Isaac Lab install (idempotent — safe to re-run)
bash scripts/install_isaac_lab.sh

# 3. Install isaac-mcp and verify
cd ~/workspaces/isaac-mcp && pixi install && pixi run server --help
```

---

## Quickstart — running the server

```bash
# stdio transport (used by Claude Desktop / mcp-cli / Claude Code)
pixi run server
```

For Claude Desktop, copy `scripts/claude_desktop_config.example.json` to:

```
~/.config/claude/claude_desktop_config.json   # Linux
~/Library/Application Support/Claude/claude_desktop_config.json  # macOS
```

**Why the wrapper command?** Claude Desktop strips environment variables when it launches subprocesses. The config wraps the launch in `bash -lc "cd lerobot-isaac-training && pixi shell -e full --as-is && ..."` so that `isaacsim` and `isaaclab` are importable before the MCP server starts.

---

## Tool catalogue

58 tools across 9 categories. Grouped by namespace prefix.

### Scene helpers (5)

| Tool | Required args | Description |
|---|---|---|
| `isaac_sim__clear_scene` | — | Delete all children of the given root prim |
| `isaac_sim__clone_prim` | `source_prim_path`, `dest_prim_path` | Duplicate a prim on the stage using USD SdfLayer CopySpec |
| `isaac_sim__create_physics_scene` | — | Initialise a physics scene with configurable gravity |
| `isaac_sim__list_prims` | — | List prims on the stage starting from a root path |
| `isaac_sim__get_prim_info` | `prim_path` | Return detailed information about a prim (type, parent, children, attributes) |

### Objects / prims (4)

| Tool | Required args | Description |
|---|---|---|
| `isaac_sim__spawn_prim` | `prim_type`, `prim_path` | Spawn a geometric prim (Cube, Sphere, Cylinder, Xform, …) |
| `isaac_sim__despawn_prim` | `prim_path` | Remove a prim from the stage |
| `isaac_sim__get_prim_pose` | `prim_path` | Get world-frame pose of a prim |
| `isaac_sim__set_prim_pose` | `prim_path`, `position`, `orientation` | Set world-frame pose of a prim |

### Lighting (2)

| Tool | Required args | Description |
|---|---|---|
| `isaac_sim__create_light` | `prim_path` | Create a USD light (Distant, Sphere, Disk, Rect, Cylinder, Dome) |
| `isaac_sim__modify_light` | `prim_path` | Modify properties of an existing light (partial update) |

### Robots (6)

| Tool | Required args | Description |
|---|---|---|
| `isaac_sim__create_robot` | `robot_type`, `prim_path` | Spawn a robot from the built-in USD asset library |
| `isaac_sim__import_urdf` | `urdf_path`, `dest_prim_path` | Import a URDF file via omni.importer.urdf |
| `isaac_sim__list_available_robots` | — | List robot types available via `isaac_sim__create_robot` |
| `isaac_sim__refresh_robot_library` | — | Re-walk assets root and refresh the robot library cache |
| `isaac_sim__get_robot_info` | `prim_path` | Return articulation info (DOF count, joint names, joint limits) |
| `isaac_sim__get_joint_config` | `prim_path` | Return detailed joint configuration for an articulated robot |

### Sensors (6)

| Tool | Required args | Description |
|---|---|---|
| `isaac_sim__attach_camera` | `prim_path` | Attach an RTX camera sensor |
| `isaac_sim__attach_imu` | `prim_path` | Attach a physics-based IMU sensor |
| `isaac_sim__attach_lidar` | `prim_path` | Attach an RTX lidar sensor |
| `isaac_sim__read_camera` | `prim_path`, `modality` | Read a frame (rgb / depth / segmentation) from a camera |
| `isaac_sim__read_imu` | `prim_path` | Read linear acceleration, angular velocity, and orientation |
| `isaac_sim__read_lidar` | `prim_path` | Read a point cloud from a lidar sensor |

### Materials (2)

| Tool | Required args | Description |
|---|---|---|
| `isaac_sim__create_material` | `prim_path` | Create a USD material (OmniPBR, OmniGlass, UsdPreviewSurface) |
| `isaac_sim__apply_material` | `prim_path`, `material_prim_path` | Bind a material prim to another prim |

### Assets / USD (4)

| Tool | Required args | Description |
|---|---|---|
| `isaac_sim__load_usd` | `usd_path`, `prim_path` | Load a USD file onto the stage |
| `isaac_sim__search_usd` | `query` | Search for USD files by name substring in the assets root |
| `isaac_sim__get_assets_root` | — | Return the Isaac Sim assets root path (Nucleus or local cache) |
| `isaac_sim__generate_3d` | — | Generate a 3D asset from a text prompt (STUB unless `ISAAC_MCP_GEN3D_ENDPOINT` is set) |

### Graphs (2)

| Tool | Required args | Description |
|---|---|---|
| `isaac_sim__create_action_graph` | `graph_path`, `nodes` | Create an OmniGraph action graph with the given nodes |
| `isaac_sim__edit_action_graph` | `graph_path` | Edit an existing OmniGraph (add/remove nodes, add connections) |

### Simulation state (12)

| Tool | Required args | Description |
|---|---|---|
| `isaac_sim__start` | — | Boot the Isaac Sim SimulationApp (first boot may take 30–60 s) |
| `isaac_sim__shutdown` | — | Shut down the SimulationApp (process becomes terminal) |
| `isaac_sim__status` | — | Return simulation status (running, headless, physics_dt, render_dt) |
| `isaac_sim__play` | — | Start or resume physics simulation |
| `isaac_sim__pause` | — | Pause physics simulation without resetting state |
| `isaac_sim__stop` | — | Stop physics simulation and reset to initial state |
| `isaac_sim__step` | — | Advance the simulation by n physics ticks |
| `isaac_sim__reset` | — | Reset the simulation world to its initial state |
| `isaac_sim__get_physics_state` | — | Return physics state (is_playing, is_paused, is_stopped, step count) |
| `isaac_sim__set_physics_params` | — | Update physics simulation parameters |
| `isaac_sim__get_joint_positions` | `prim_path` | Return current joint positions (radians) for an articulated robot |
| `isaac_sim__set_joint_positions` | `prim_path`, `positions` | Set joint positions for an articulated robot |

### IsaacLab environments (6)

| Tool | Required args | Description |
|---|---|---|
| `isaac_lab__list_tasks` | — | List Isaac Lab gymnasium-registered RL tasks |
| `isaac_lab__task_info` | `task` | Return obs space, action space, and episode length for a task |
| `isaac_lab__instantiate_env` | `task` | Instantiate an Isaac Lab gymnasium environment (acquires runtime lock) |
| `isaac_lab__env_reset` | — | Reset the instantiated environment to its initial state |
| `isaac_lab__env_step` | `actions` | Step the environment once; returns obs/reward/done summary |
| `isaac_lab__env_close` | — | Close the environment and release the runtime lock |

### IsaacLab training (6)

| Tool | Required args | Description |
|---|---|---|
| `isaac_lab__train_start` | `task`, `algo` | Launch an Isaac Lab `train.py` subprocess (acquires runtime lock) |
| `isaac_lab__train_stop` | `job_id` | Stop a running training job (SIGTERM → SIGKILL fallback) |
| `isaac_lab__train_status` | `job_id` | Return job status: running flag, returncode, log path, latest metrics |
| `isaac_lab__train_list` | — | List all known training/play jobs and their current status |
| `isaac_lab__play_start` | `task`, `algo`, `checkpoint` | Launch an Isaac Lab `play.py` subprocess to run a trained policy |
| `isaac_lab__tb_metrics` | `job_id` | Read TensorBoard scalar series from a training job's log directory |

**Also exposed (lifecycle helpers visible in status):**

| Tool | Required args | Description |
|---|---|---|
| `isaac_sim__list_environments` | — | List built-in Isaac Sim environment USD presets |
| `isaac_sim__load_environment` | `name` | Load a built-in Isaac Sim environment by name |
| `isaac_sim__get_isaac_logs` | — | Return recent log entries from the Isaac MCP in-memory ring buffer |

#### Built-in environment names (used by `isaac_sim__load_environment`)

The following 8 names are accepted by `isaac_sim__load_environment`. They map to USD files under `<assets_root>/Isaac/Environments/`:

| Name | Description |
|---|---|
| `Simple_Room` | Minimal indoor room |
| `Hospital` | Hospital interior |
| `Office` | Office interior |
| `Warehouse` | Warehouse floor plan |
| `Outdoor` | Outdoor terrain |
| `Grid_Ground` | Default gridroom |
| `Black_Gridroom` | Black gridroom variant |
| `White_Gridroom` | White gridroom variant |

---

## Security stance

**Constraint C3 (locked):** No `execute_script` / arbitrary-Python tool. Every tool has a narrow, typed schema.

What is **NOT** exposed:
- No `execute_script` (arbitrary Python in the sim process)
- No `reload_script`
- No `eval` or `exec` surface
- No file-write outside paths the individual tools explicitly control
- `generate_3d` is a **STUB** unless `ISAAC_MCP_GEN3D_ENDPOINT` is set — it returns an error by default

### Temporary file handling

`isaac_sim__generate_3d` downloads a USD file to a system temporary directory (`/tmp`) and loads it onto the stage. On error, the temporary file is removed automatically. On success, the `tmp_usd_path` field in the result contains the path; callers that want a permanent copy should move or copy it out of `/tmp`.

---

## Known limitations

- **Single `SimulationApp` lifecycle**: once `isaac_sim__shutdown` is called, the server process is terminal. A second `isaac_sim__start` returns `SIM_LIFECYCLE_TERMINAL`. Restart the server process to start a new simulation session.
- **Training subprocess locks in-process tools**: when `isaac_lab__train_start` holds the `RuntimeLock`, all `isaac_sim__*` tools and `isaac_lab__instantiate_env` return `RUNTIME_LOCKED`. Use `isaac_lab__train_stop` to release.
- **`--headless` deprecation in Isaac Lab v3.0**: the `--headless` flag is deprecated in Isaac Lab v3.0; the server uses the replacement API. Some third-party task configs may still pass `--headless` and print deprecation warnings.
- **`generate_3d` requires external endpoint**: the tool is a stub. Set `ISAAC_MCP_GEN3D_ENDPOINT` to a compatible generative-3D service URL to enable it.
- **RTX 3080 / consumer GPUs**: Isaac Sim officially requires an RTX Quadro or RTX Ada card. Consumer RTX cards (3080, 4090, etc.) are below the official spec but work in practice.

---

## Configuration

All configuration is via environment variables. None are required for basic operation.

| Variable | Default | Description |
|---|---|---|
| `ISAAC_MCP_HEADLESS_DEFAULT` | `true` | Default headless mode for `isaac_sim__start` |
| `ISAAC_MCP_PHYSICS_DT` | `0.016667` | Default physics timestep (seconds) |
| `ISAAC_MCP_RENDERING_DT` | `0.016667` | Default rendering timestep (seconds) |
| `ISAAC_MCP_LAB_WORKSPACE` | `~/IsaacLab` | Path to the Isaac Lab workspace |
| `ISAAC_MCP_TRAIN_LOG_ROOT` | `~/isaac-mcp-logs` | Root directory for training job logs |
| `ISAAC_MCP_LOCK_PATH` | `/tmp/isaac-mcp.lock` | Filesystem path for the `RuntimeLock` lockfile |
| `ISAAC_MCP_ALLOW_UNSAFE` | (reserved) | Reserved — currently unused |
| `ISAAC_MCP_GEN3D_ENDPOINT` | (unset) | URL of a generative-3D service; enables `isaac_sim__generate_3d` |

---

## Development

```bash
pixi run lint      # ruff + black --check + mypy
pixi run test      # unit tests (no Isaac Sim required)
pixi run cov       # unit tests with coverage report (≥80% required)
pixi run test-int  # integration tests (requires ISAAC_INTEGRATION=1 and a real GPU)
```

Run formatting:

```bash
pixi run fmt       # ruff --fix + black
```

---

## License

MIT — see [LICENSE](LICENSE).
