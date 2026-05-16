# isaac-mcp — Repo-Local Instructions

## What this is
MCP server exposing NVIDIA Isaac Sim 6.0 + Isaac Lab v3.0 to AI agents over stdio JSON-RPC. **58 tools** across 9 categories. Pixi-installable. Python 3.12.

## Hard invariants — DO NOT regress

1. **No `execute_script` / `reload_script` / `eval` / `exec` on tool input.** Every tool ships a narrow typed schema. Diverges deliberately from upstream `isaacsim-mcp-server` PyPI pkg. See `docs/ARCHITECTURE.md` §Security and `README.md` security section. If a future tool needs dynamic behavior, design a narrow API — never a code-eval escape hatch.

2. **No `from isaacsim.*` / `from omni.*` / `from pxr.*` at module top level.** `SimulationApp` must be constructed *before* those imports. Bridge enforces lazy import inside method bodies. Linter pragma: `# noqa: PLC0415` on the deferred imports. Violations break the server at startup.

3. **`SimulationApp` is one-shot per process.** Once `shutdown_sim` runs, the process is terminal — `start_sim` after `shutdown_sim` MUST return `SIM_LIFECYCLE_TERMINAL` (require server restart). This is an Isaac Sim limitation, not a bug.

4. **`RuntimeLock` is a module-level singleton** in `bridge/runtime_lock.py` via `get_runtime_lock()`. Do NOT create fresh `RuntimeLock()` instances ad-hoc in tools — the OS-level flock fd belongs to the singleton or it leaks. Tests reset via `reset_runtime_lock_for_testing()`.

5. **`isaac_sim__start` acquires the lock as `"in_process"`; `isaac_lab__train_start` acquires it as `"train_subprocess:<pid>"`.** Conflict → `RUNTIME_LOCKED`. The mutex is what keeps in-process Isaac Sim and Isaac Lab subprocess training from corrupting each other.

6. **Stdio is reserved for MCP JSON-RPC.** Logger goes to stderr ONLY (`logger.py` enforces `stream=sys.stderr`). Never `print()` to stdout in `src/` — would corrupt the JSON-RPC stream.

7. **Subprocess command construction uses Popen list-form, never shell=True.** `train_start.extra_args` is allowlist-filtered against a fixed set of Isaac Lab flags.

## Tool count gate
`tools/list` must return exactly **58** tools (46 `isaac_sim__*` + 12 `isaac_lab__*`). Asserted in `tests/unit/test_adapters.py::test_total_tool_count_locked` and `scripts/_check_tool_count.py`. Changing this requires updating both assertion locations + `README.md` + `docs/ARCHITECTURE.md` + `plans/comprehensive-plan.md` §10.

## README ↔ code drift gate
`tests/unit/test_readme_consistency.py` asserts every registered tool name appears in `README.md`. Any new tool MUST be documented before merging.

## Install model
**Pixi env intentionally does NOT include `isaacsim` / `isaaclab`.** User activates `~/workspaces/lerobot-isaac-training` pixi env first (`pixi shell -e full`), then `cd ~/workspaces/isaac-mcp && pixi run server`. Adding `isaacsim`/`isaaclab` to this repo's `[pypi-dependencies]` is a regression — would force this env to re-download ~15 GB on every install.

## Coverage gate
≥80% line coverage on `src/isaac_mcp/`. Currently 84.29%. Don't lower the gate. If a refactor drops coverage, add tests rather than relaxing `--cov-fail-under`.

## Phase plan
`plans/comprehensive-plan.md` is the canonical spec. v0.1.0 SHIPPED — 6 phases (P1, P2, P3, P4, P4b, P5, P6) + a fix pass. Future work is in §8 "Future Work" — explicitly out of v0.1 scope.

## Quick commands
```bash
pixi install                                          # one-time
pixi run lint                                         # ruff + black + mypy
pixi run test                                         # 647 unit tests
pixi run cov                                          # coverage + ≥80% gate
pixi run server                                       # stdio server
bash scripts/verify_install.sh                        # requires active lerobot pixi env
ISAAC_INTEGRATION=1 pixi run test-int                 # integration tests (requires real isaacsim/isaaclab)
```
