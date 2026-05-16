"""
Unit tests for SimAppManager singleton and lifecycle.

Uses the _mock_isaac_modules fixture from conftest.py (session-scoped, autouse).
Each test calls reset_for_testing() to get a clean singleton.
"""

from __future__ import annotations

import types

import pytest

from isaac_mcp.bridge.sim_app import SimAppManager, reset_for_testing
from isaac_mcp.utils.exceptions import IsaacMCPError
from isaac_mcp.utils.operation_result import ErrorCodes


@pytest.fixture(autouse=True)
def clean_singleton():
    """Reset SimAppManager singleton before and after each test."""
    reset_for_testing()
    yield
    reset_for_testing()


# ---------------------------------------------------------------------------
# Singleton property
# ---------------------------------------------------------------------------


class TestSingleton:
    def test_same_instance_returned(self) -> None:
        a = SimAppManager()
        b = SimAppManager()
        assert a is b

    def test_reset_for_testing_creates_new_instance(self) -> None:
        a = SimAppManager()
        reset_for_testing()
        b = SimAppManager()
        assert a is not b

    def test_initial_state_not_running(self) -> None:
        mgr = SimAppManager()
        assert mgr.is_running() is False
        assert mgr.is_terminal() is False


# ---------------------------------------------------------------------------
# ensure_app — idempotency
# ---------------------------------------------------------------------------


class TestEnsureApp:
    def test_ensure_app_calls_simulation_app_constructor(self, _mock_isaac_modules) -> None:
        """ensure_app() should call SimulationApp (stubbed by conftest)."""
        import sys

        call_log: list[dict] = []

        def mock_sim_app(*args, **kwargs):
            call_log.append({"args": args, "kwargs": kwargs})
            return types.SimpleNamespace(close=lambda: None, update=lambda: None)

        sys.modules["isaacsim"].SimulationApp = mock_sim_app

        mgr = SimAppManager()
        app = mgr.ensure_app(headless=True, physics_dt=1 / 60, rendering_dt=1 / 60)

        assert len(call_log) == 1
        assert call_log[0]["args"][0] == {"headless": True}
        assert app is not None

    def test_ensure_app_idempotent_same_headless(self, _mock_isaac_modules) -> None:
        """Second ensure_app with same headless returns the same app object."""
        import sys

        stub = types.SimpleNamespace(close=lambda: None, update=lambda: None)
        sys.modules["isaacsim"].SimulationApp = lambda *a, **kw: stub

        mgr = SimAppManager()
        app1 = mgr.ensure_app(headless=True, physics_dt=1 / 60, rendering_dt=1 / 60)
        app2 = mgr.ensure_app(headless=True, physics_dt=1 / 60, rendering_dt=1 / 60)
        assert app1 is app2

    def test_ensure_app_raises_already_running_on_headless_mismatch(
        self, _mock_isaac_modules
    ) -> None:
        """ensure_app with different headless raises SIM_ALREADY_RUNNING."""
        import sys

        sys.modules["isaacsim"].SimulationApp = lambda *a, **kw: types.SimpleNamespace(
            close=lambda: None, update=lambda: None
        )

        mgr = SimAppManager()
        mgr.ensure_app(headless=True, physics_dt=1 / 60, rendering_dt=1 / 60)

        with pytest.raises(IsaacMCPError) as exc_info:
            mgr.ensure_app(headless=False, physics_dt=1 / 60, rendering_dt=1 / 60)

        assert exc_info.value.error_code == ErrorCodes.SIM_ALREADY_RUNNING

    def test_ensure_app_raises_import_error(self) -> None:
        """ensure_app raises SIM_IMPORT_FAILED when isaacsim is not importable."""
        import sys

        # Remove the isaacsim stub to simulate missing package
        saved = sys.modules.pop("isaacsim", None)
        try:
            mgr = SimAppManager()
            with pytest.raises(IsaacMCPError) as exc_info:
                mgr.ensure_app(headless=True, physics_dt=1 / 60, rendering_dt=1 / 60)
            assert exc_info.value.error_code == ErrorCodes.SIM_IMPORT_FAILED
        finally:
            if saved is not None:
                sys.modules["isaacsim"] = saved

    def test_is_running_true_after_ensure_app(self, _mock_isaac_modules) -> None:
        import sys

        sys.modules["isaacsim"].SimulationApp = lambda *a, **kw: types.SimpleNamespace(
            close=lambda: None, update=lambda: None
        )

        mgr = SimAppManager()
        mgr.ensure_app(headless=True, physics_dt=1 / 60, rendering_dt=1 / 60)
        assert mgr.is_running() is True


# ---------------------------------------------------------------------------
# Terminal state
# ---------------------------------------------------------------------------


class TestTerminalState:
    def test_lifecycle_terminal_after_shutdown(self, _mock_isaac_modules) -> None:
        """After shutdown(), ensure_app raises SIM_LIFECYCLE_TERMINAL."""
        import sys

        sys.modules["isaacsim"].SimulationApp = lambda *a, **kw: types.SimpleNamespace(
            close=lambda: None, update=lambda: None
        )

        mgr = SimAppManager()
        mgr.ensure_app(headless=True, physics_dt=1 / 60, rendering_dt=1 / 60)
        mgr.shutdown()

        assert mgr.is_terminal() is True
        assert mgr.is_running() is False

        with pytest.raises(IsaacMCPError) as exc_info:
            mgr.ensure_app(headless=True, physics_dt=1 / 60, rendering_dt=1 / 60)

        assert exc_info.value.error_code == ErrorCodes.SIM_LIFECYCLE_TERMINAL

    def test_is_terminal_false_before_shutdown(self, _mock_isaac_modules) -> None:
        import sys

        sys.modules["isaacsim"].SimulationApp = lambda *a, **kw: types.SimpleNamespace(
            close=lambda: None, update=lambda: None
        )

        mgr = SimAppManager()
        mgr.ensure_app(headless=True, physics_dt=1 / 60, rendering_dt=1 / 60)
        assert mgr.is_terminal() is False


# ---------------------------------------------------------------------------
# get_world — before ensure_app
# ---------------------------------------------------------------------------


class TestGetWorld:
    def test_get_world_raises_sim_not_running_before_ensure_app(self) -> None:
        """get_world() without prior ensure_app raises SIM_NOT_RUNNING."""
        mgr = SimAppManager()
        with pytest.raises(IsaacMCPError) as exc_info:
            mgr.get_world()
        assert exc_info.value.error_code == ErrorCodes.SIM_NOT_RUNNING

    def test_get_world_after_ensure_app(self, _mock_isaac_modules) -> None:
        """get_world() returns a World object after ensure_app()."""
        import sys
        import types

        # Stub World
        mock_world = types.SimpleNamespace(reset=lambda: None)
        sys.modules["isaacsim.core.api.world"].World = lambda physics_dt, rendering_dt: mock_world

        sys.modules["isaacsim"].SimulationApp = lambda *a, **kw: types.SimpleNamespace(
            close=lambda: None, update=lambda: None
        )

        mgr = SimAppManager()
        mgr.ensure_app(headless=True, physics_dt=1 / 60, rendering_dt=1 / 60)
        world = mgr.get_world()
        assert world is mock_world

    def test_get_world_idempotent(self, _mock_isaac_modules) -> None:
        """get_world() returns the same World object on repeated calls."""
        import sys
        import types

        call_count = {"n": 0}

        def make_world(**kwargs):
            call_count["n"] += 1
            return types.SimpleNamespace(reset=lambda: None)

        sys.modules["isaacsim.core.api.world"].World = make_world
        sys.modules["isaacsim"].SimulationApp = lambda *a, **kw: types.SimpleNamespace(
            close=lambda: None, update=lambda: None
        )

        mgr = SimAppManager()
        mgr.ensure_app(headless=True, physics_dt=1 / 60, rendering_dt=1 / 60)
        w1 = mgr.get_world()
        w2 = mgr.get_world()
        assert w1 is w2
        assert call_count["n"] == 1


# ---------------------------------------------------------------------------
# info property
# ---------------------------------------------------------------------------


class TestInfo:
    def test_info_before_start(self) -> None:
        mgr = SimAppManager()
        info = mgr.info
        assert info["running"] is False
        assert info["terminal"] is False
        assert info["headless"] is None

    def test_info_after_start(self, _mock_isaac_modules) -> None:
        import sys

        sys.modules["isaacsim"].SimulationApp = lambda *a, **kw: types.SimpleNamespace(
            close=lambda: None, update=lambda: None
        )

        mgr = SimAppManager()
        mgr.ensure_app(headless=True, physics_dt=1 / 60, rendering_dt=1 / 60)
        info = mgr.info
        assert info["running"] is True
        assert info["headless"] is True
        assert info["physics_dt"] == pytest.approx(1 / 60)
