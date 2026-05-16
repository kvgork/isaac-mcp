"""
Integration smoke test for Isaac Lab task listing and task info.

Skipped unless ISAAC_INTEGRATION=1 AND isaacsim is importable.

Usage (inside lerobot-isaac-training pixi env):
    ISAAC_INTEGRATION=1 pixi run -- pytest tests/integration/test_lab_smoke.py -v
"""

from __future__ import annotations

import os

import pytest

# Skip if isaacsim is not importable OR env var is not set
isaacsim = pytest.importorskip("isaacsim")

pytestmark = pytest.mark.skipif(
    not os.getenv("ISAAC_INTEGRATION"),
    reason="Set ISAAC_INTEGRATION=1 and run inside lerobot-isaac-training pixi env",
)


@pytest.mark.integration
def test_list_tasks_after_sim_start() -> None:
    """
    Start sim → list_tasks → assert ≥1 id matches 'Isaac-*' or 'isaaclab'.

    Isaac Lab tasks register only after import + sim boot.
    """
    from isaac_mcp.bridge.sim_app import reset_for_testing
    from isaac_mcp.tools.lab_env_tools import list_tasks
    from isaac_mcp.tools.sim_lifecycle_tools import shutdown_sim, start_sim

    reset_for_testing()

    try:
        start_result = start_sim(headless=True)
        assert start_result.success, f"start_sim failed: {start_result.error}"

        tasks_result = list_tasks()
        assert tasks_result.success, f"list_tasks failed: {tasks_result.error}"

        task_ids = tasks_result.data.get("tasks", [])
        assert len(task_ids) >= 1, "Expected at least one Isaac task registered"

        # At least one task should match Isaac-* or isaaclab pattern
        isaac_tasks = [t for t in task_ids if t.startswith("Isaac-") or "isaaclab" in t.lower()]
        assert (
            len(isaac_tasks) >= 1
        ), f"Expected at least one Isaac-* or isaaclab task, got: {task_ids}"

    finally:
        shutdown_sim()


@pytest.mark.integration
def test_task_info_contains_observation_space() -> None:
    """
    Start sim → list_tasks → task_info(first_isaac_task) → assert 'observation_space' in result.

    Closes env after inspection.
    """
    from isaac_mcp.bridge.sim_app import reset_for_testing
    from isaac_mcp.tools.lab_env_tools import list_tasks, task_info
    from isaac_mcp.tools.sim_lifecycle_tools import shutdown_sim, start_sim

    reset_for_testing()

    try:
        start_result = start_sim(headless=True)
        assert start_result.success, f"start_sim failed: {start_result.error}"

        tasks_result = list_tasks()
        assert tasks_result.success

        task_ids = tasks_result.data.get("tasks", [])
        isaac_tasks = [t for t in task_ids if t.startswith("Isaac-")]
        assert len(isaac_tasks) >= 1, "No Isaac-* tasks found"

        first_task = isaac_tasks[0]
        info_result = task_info(task=first_task)
        assert info_result.success, f"task_info({first_task!r}) failed: {info_result.error}"
        assert (
            "observation_space" in info_result.data
        ), f"observation_space missing from task_info result: {info_result.data}"

    finally:
        shutdown_sim()
