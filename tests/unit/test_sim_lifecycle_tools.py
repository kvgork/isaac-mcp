"""
Unit tests for sim_lifecycle_tools.

4 tests per function: happy path, validation error, sim-not-running, downstream exception.
Additional TestLockIntegration class verifies RuntimeLock acquire/release integration (H2 fix).
"""

from __future__ import annotations

import pytest

from isaac_mcp.bridge.sim_app import reset_for_testing
from isaac_mcp.tools.sim_lifecycle_tools import (
    get_sim_status,
    reset_sim,
    shutdown_sim,
    start_sim,
    step_sim,
)
from isaac_mcp.utils.operation_result import ErrorCodes


@pytest.fixture(autouse=True)
def reset_sim_singleton():
    """Reset SimAppManager singleton and RuntimeLock before/after every test for isolation."""
    from isaac_mcp.bridge.runtime_lock import reset_runtime_lock_for_testing

    reset_for_testing()
    reset_runtime_lock_for_testing()
    yield
    reset_for_testing()
    reset_runtime_lock_for_testing()


# ---------------------------------------------------------------------------
# start_sim
# ---------------------------------------------------------------------------


class TestStartSim:
    def test_happy_path(self):
        """start_sim boots the sim and returns success."""
        from unittest.mock import MagicMock, patch

        # Reset the runtime lock singleton so the acquire succeeds cleanly
        from isaac_mcp.bridge.runtime_lock import reset_runtime_lock_for_testing

        reset_runtime_lock_for_testing()
        mock_lock = MagicMock()
        mock_lock.acquire.return_value = True
        with patch("isaac_mcp.tools.sim_lifecycle_tools.get_runtime_lock", return_value=mock_lock):
            result = start_sim(headless=True)
        assert result.success is True
        assert "running" in result.data

    def test_invalid_physics_dt(self):
        """Negative physics_dt triggers INVALID_PARAMETER."""
        result = start_sim(physics_dt=-0.01)
        assert result.success is False
        assert result.error_code == ErrorCodes.INVALID_PARAMETER

    def test_invalid_rendering_dt(self):
        """Zero rendering_dt triggers INVALID_PARAMETER."""
        result = start_sim(rendering_dt=0.0)
        assert result.success is False
        assert result.error_code == ErrorCodes.INVALID_PARAMETER

    def test_downstream_import_exception(self, monkeypatch):
        """IsaacMCPError from ensure_app → propagated as error result."""
        from isaac_mcp.bridge import sim_app as _sam
        from isaac_mcp.utils.exceptions import IsaacMCPError

        def _raise(self, **kw):
            raise IsaacMCPError("import failed", error_code=ErrorCodes.SIM_IMPORT_FAILED)

        monkeypatch.setattr(_sam.SimAppManager, "ensure_app", _raise)

        result = start_sim(headless=True)
        assert result.success is False
        assert result.error_code == ErrorCodes.SIM_IMPORT_FAILED

    def test_already_running_idempotent(self):
        """Calling start_sim twice with same settings is idempotent (success)."""
        from unittest.mock import MagicMock, patch

        from isaac_mcp.bridge.runtime_lock import reset_runtime_lock_for_testing

        reset_runtime_lock_for_testing()
        mock_lock = MagicMock()
        mock_lock.acquire.return_value = True
        with patch("isaac_mcp.tools.sim_lifecycle_tools.get_runtime_lock", return_value=mock_lock):
            r1 = start_sim(headless=True)
            r2 = start_sim(headless=True)
        assert r1.success is True
        assert r2.success is True


# ---------------------------------------------------------------------------
# shutdown_sim
# ---------------------------------------------------------------------------


class TestShutdownSim:
    def test_happy_path(self):
        """shutdown_sim succeeds when sim is running."""
        from unittest.mock import MagicMock, patch

        from isaac_mcp.bridge.runtime_lock import reset_runtime_lock_for_testing

        reset_runtime_lock_for_testing()
        mock_lock = MagicMock()
        mock_lock.acquire.return_value = True
        with patch("isaac_mcp.tools.sim_lifecycle_tools.get_runtime_lock", return_value=mock_lock):
            start_sim(headless=True)
            result = shutdown_sim()
        assert result.success is True

    def test_sim_not_running(self):
        """shutdown_sim returns SIM_NOT_RUNNING if sim never started."""
        result = shutdown_sim()
        assert result.success is False
        assert result.error_code == ErrorCodes.SIM_NOT_RUNNING

    def test_downstream_exception(self, monkeypatch):
        """Exception in shutdown() is caught and returned as error."""
        from unittest.mock import MagicMock, patch

        from isaac_mcp.bridge import sim_app as _sam
        from isaac_mcp.bridge.runtime_lock import reset_runtime_lock_for_testing

        reset_runtime_lock_for_testing()
        mock_lock = MagicMock()
        mock_lock.acquire.return_value = True
        with patch("isaac_mcp.tools.sim_lifecycle_tools.get_runtime_lock", return_value=mock_lock):
            start_sim(headless=True)

        def _bad_shutdown(self):
            raise RuntimeError("close() exploded")

        monkeypatch.setattr(_sam.SimAppManager, "shutdown", _bad_shutdown)
        result = shutdown_sim()
        assert result.success is False

    def test_double_shutdown(self):
        """Second shutdown returns SIM_NOT_RUNNING."""
        from unittest.mock import MagicMock, patch

        from isaac_mcp.bridge.runtime_lock import reset_runtime_lock_for_testing

        reset_runtime_lock_for_testing()
        mock_lock = MagicMock()
        mock_lock.acquire.return_value = True
        with patch("isaac_mcp.tools.sim_lifecycle_tools.get_runtime_lock", return_value=mock_lock):
            start_sim(headless=True)
            shutdown_sim()
            result = shutdown_sim()
        assert result.success is False
        # After terminal state, is_running() is False, so SIM_NOT_RUNNING
        assert result.error_code == ErrorCodes.SIM_NOT_RUNNING


# ---------------------------------------------------------------------------
# step_sim
# ---------------------------------------------------------------------------


class TestStepSim:
    def test_happy_path(self):
        """step_sim with n=3 returns steps_completed=3."""
        start_sim(headless=True)
        result = step_sim(n=3)
        assert result.success is True
        assert result.data["steps_completed"] == 3

    def test_sim_not_running(self):
        """step_sim returns SIM_NOT_RUNNING before start."""
        result = step_sim()
        assert result.success is False
        assert result.error_code == ErrorCodes.SIM_NOT_RUNNING

    def test_invalid_n_zero(self):
        """n=0 triggers INVALID_PARAMETER."""
        start_sim(headless=True)
        result = step_sim(n=0)
        assert result.success is False
        assert result.error_code == ErrorCodes.INVALID_PARAMETER

    def test_invalid_n_negative(self):
        """n=-1 triggers INVALID_PARAMETER."""
        start_sim(headless=True)
        result = step_sim(n=-1)
        assert result.success is False
        assert result.error_code == ErrorCodes.INVALID_PARAMETER

    def test_downstream_exception(self, monkeypatch):
        """Exception in sim.step() is caught and returned as error."""
        from isaac_mcp.bridge import sim_app as _sam

        start_sim(headless=True)

        def _bad_step(self, **kw):
            raise RuntimeError("physics exploded")

        monkeypatch.setattr(_sam.SimAppManager, "step", _bad_step)
        result = step_sim(n=1)
        assert result.success is False


# ---------------------------------------------------------------------------
# reset_sim
# ---------------------------------------------------------------------------


class TestResetSim:
    def test_happy_path(self):
        """reset_sim succeeds when sim is running."""
        start_sim(headless=True)
        result = reset_sim()
        assert result.success is True

    def test_sim_not_running(self):
        """reset_sim returns SIM_NOT_RUNNING before start."""
        result = reset_sim()
        assert result.success is False
        assert result.error_code == ErrorCodes.SIM_NOT_RUNNING

    def test_downstream_exception(self, monkeypatch):
        """Exception in world.reset() is caught."""
        from isaac_mcp.bridge import sim_app as _sam

        start_sim(headless=True)

        def _bad_reset(self):
            raise RuntimeError("world.reset() failed")

        monkeypatch.setattr(_sam.SimAppManager, "reset", _bad_reset)
        result = reset_sim()
        assert result.success is False

    def test_returns_message(self):
        """reset_sim data contains a message field."""
        start_sim(headless=True)
        result = reset_sim()
        assert result.success is True
        assert "message" in result.data


# ---------------------------------------------------------------------------
# get_sim_status
# ---------------------------------------------------------------------------


class TestGetSimStatus:
    def test_happy_path_not_running(self):
        """Status before start shows running=False."""
        result = get_sim_status()
        assert result.success is True
        assert result.data["running"] is False

    def test_happy_path_running(self):
        """Status after start shows running=True."""
        start_sim(headless=True)
        result = get_sim_status()
        assert result.success is True
        assert result.data["running"] is True

    def test_status_has_expected_keys(self):
        """Status result contains all required keys."""
        result = get_sim_status()
        assert result.success is True
        for key in ("running", "headless", "physics_dt", "rendering_dt", "terminal"):
            assert key in result.data

    def test_terminal_flag_after_shutdown(self):
        """Terminal flag is set after shutdown."""
        start_sim(headless=True)
        shutdown_sim()
        result = get_sim_status()
        assert result.success is True
        assert result.data["terminal"] is True


# ---------------------------------------------------------------------------
# TestLockIntegration (H2 fix)
# ---------------------------------------------------------------------------


class TestLockIntegration:
    """Verify that start_sim acquires the RuntimeLock and shutdown_sim releases it."""

    @pytest.fixture(autouse=True)
    def _reset_lock(self):
        from isaac_mcp.bridge.runtime_lock import reset_runtime_lock_for_testing

        reset_runtime_lock_for_testing()
        yield
        reset_runtime_lock_for_testing()

    def test_start_sim_acquires_in_process_lock(self):
        """After start_sim, the lock's acquire method should have been called."""
        from unittest.mock import MagicMock, patch

        mock_lock = MagicMock()
        mock_lock.acquire.return_value = True
        with patch("isaac_mcp.tools.sim_lifecycle_tools.get_runtime_lock", return_value=mock_lock):
            result = start_sim(headless=True)
        assert result.success is True
        mock_lock.acquire.assert_called_once_with("in_process")

    def test_shutdown_sim_releases_lock(self):
        """After shutdown_sim, the lock's release method should have been called."""
        from unittest.mock import MagicMock, patch

        mock_lock = MagicMock()
        mock_lock.acquire.return_value = True
        with patch("isaac_mcp.tools.sim_lifecycle_tools.get_runtime_lock", return_value=mock_lock):
            start_sim(headless=True)
            result = shutdown_sim()
        assert result.success is True
        mock_lock.release.assert_called_with("in_process")

    def test_start_sim_when_lock_held_returns_runtime_locked(self):
        """
        If the RuntimeLock is held by another owner (e.g. a training subprocess),
        start_sim rolls back the sim and returns RUNTIME_LOCKED.
        """
        from unittest.mock import MagicMock, patch

        from isaac_mcp.bridge import sim_app as _sam

        mock_lock = MagicMock()
        mock_lock.acquire.return_value = False  # lock already held
        mock_lock.current_owner.return_value = "train_subprocess:42"

        shutdown_called = []

        original_shutdown = _sam.SimAppManager.shutdown

        def tracking_shutdown(self):
            shutdown_called.append(True)
            original_shutdown(self)

        with (
            patch("isaac_mcp.tools.sim_lifecycle_tools.get_runtime_lock", return_value=mock_lock),
            patch.object(_sam.SimAppManager, "shutdown", tracking_shutdown),
        ):
            result = start_sim(headless=True)

        assert result.success is False
        assert result.error_code == ErrorCodes.RUNTIME_LOCKED
        # The sim should have been shut down as a rollback
        assert len(shutdown_called) >= 1
