"""
Integration smoke test for Isaac Sim lifecycle.

Skipped unless ISAAC_INTEGRATION=1 AND isaacsim is importable.

Usage (inside lerobot-isaac-training pixi env):
    ISAAC_INTEGRATION=1 pixi run -- pytest tests/integration/test_sim_smoke.py -v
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
def test_sim_start_step_status_shutdown() -> None:
    """
    Start sim headless → step 5 times → check status → shutdown.

    Verifies no exception is raised and that status.running is True
    between start and shutdown.
    """
    from isaac_mcp.bridge.sim_app import reset_for_testing
    from isaac_mcp.tools.sim_lifecycle_tools import (
        get_sim_status,
        shutdown_sim,
        start_sim,
        step_sim,
    )

    # Ensure clean state
    reset_for_testing()

    try:
        # Start sim
        result = start_sim(headless=True)
        assert result.success, f"start_sim failed: {result.error}"

        # Step 5 times
        step_result = step_sim(n=5)
        assert step_result.success, f"step_sim failed: {step_result.error}"

        # Check status
        status_result = get_sim_status()
        assert status_result.success
        assert status_result.data["running"] is True

    finally:
        # Always shutdown
        shutdown_result = shutdown_sim()
        assert shutdown_result.success, f"shutdown_sim failed: {shutdown_result.error}"

        # Status should reflect shutdown
        final_status = get_sim_status()
        # After shutdown, SIM_NOT_RUNNING or terminal
        assert not final_status.success or final_status.data.get("running") is False
