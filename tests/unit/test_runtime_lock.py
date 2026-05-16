"""
Unit tests for RuntimeLock filesystem mutex.

Tests: acquire/release, contention, stale-pid recovery, context-manager,
       singleton behaviour (get_runtime_lock / reset_runtime_lock_for_testing).
"""

from __future__ import annotations

import os
from pathlib import Path
from unittest.mock import patch

import pytest

from isaac_mcp.bridge.runtime_lock import (
    RuntimeLock,
    get_runtime_lock,
    reset_runtime_lock_for_testing,
)
from isaac_mcp.utils.exceptions import IsaacMCPError
from isaac_mcp.utils.operation_result import ErrorCodes


@pytest.fixture()
def lock_path(tmp_path: Path) -> Path:
    """Return a temp path for the lockfile (does not yet exist)."""
    return tmp_path / "test-isaac-mcp.lock"


@pytest.fixture()
def lock(lock_path: Path) -> RuntimeLock:
    """Return a fresh RuntimeLock; release after test."""
    rl = RuntimeLock(lock_path)
    yield rl
    # Cleanup: if still held, release
    if rl._fd is not None:
        try:
            rl.release("cleanup")
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Basic acquire / release
# ---------------------------------------------------------------------------


class TestAcquireRelease:
    def test_acquire_returns_true(self, lock: RuntimeLock) -> None:
        result = lock.acquire("in_process")
        assert result is True
        lock.release("in_process")

    def test_release_removes_lockfile(self, lock: RuntimeLock, lock_path: Path) -> None:
        lock.acquire("in_process")
        lock.release("in_process")
        assert not lock_path.exists()

    def test_acquire_after_release_succeeds(self, lock: RuntimeLock) -> None:
        assert lock.acquire("in_process")
        lock.release("in_process")
        assert lock.acquire("in_process")
        lock.release("in_process")

    def test_current_owner_after_acquire(self, lock: RuntimeLock) -> None:
        lock.acquire("in_process")
        owner = lock.current_owner()
        assert owner == "in_process"
        lock.release("in_process")

    def test_current_owner_none_after_release(self, lock: RuntimeLock) -> None:
        lock.acquire("in_process")
        lock.release("in_process")
        assert lock.current_owner() is None

    def test_current_owner_none_when_no_lockfile(self, lock: RuntimeLock) -> None:
        assert lock.current_owner() is None


# ---------------------------------------------------------------------------
# Contention — second RuntimeLock instance on same file
# ---------------------------------------------------------------------------


class TestContention:
    def test_second_acquire_returns_false(self, lock_path: Path) -> None:
        lock1 = RuntimeLock(lock_path)
        lock2 = RuntimeLock(lock_path)
        try:
            assert lock1.acquire("owner_a")
            result = lock2.acquire("owner_b")
            assert result is False
        finally:
            lock1.release("owner_a")

    def test_second_acquire_succeeds_after_first_released(self, lock_path: Path) -> None:
        lock1 = RuntimeLock(lock_path)
        lock2 = RuntimeLock(lock_path)
        lock1.acquire("owner_a")
        lock1.release("owner_a")
        assert lock2.acquire("owner_b")
        lock2.release("owner_b")


# ---------------------------------------------------------------------------
# Stale-PID recovery
# ---------------------------------------------------------------------------


class TestStalePid:
    def test_current_owner_returns_none_for_stale_pid(self, lock_path: Path) -> None:
        """Write a lockfile with a PID that does not exist → current_owner returns None."""
        # Use a PID that almost certainly doesn't exist
        dead_pid = 2**20 - 1  # very large PID unlikely to be in use
        lock_path.write_text(f"train_subprocess:{dead_pid}\n{dead_pid}\n")

        lock = RuntimeLock(lock_path)

        # Mock os.kill to simulate the PID being gone
        def fake_kill(pid, sig):
            if pid == dead_pid:
                raise ProcessLookupError(f"No such process: {pid}")
            os.kill(pid, sig)

        with patch("isaac_mcp.bridge.runtime_lock.os.kill", side_effect=fake_kill):
            owner = lock.current_owner()

        assert owner is None


# ---------------------------------------------------------------------------
# Context-manager
# ---------------------------------------------------------------------------


class TestContextManager:
    def test_context_manager_acquires_and_releases(self, lock_path: Path) -> None:
        lock = RuntimeLock(lock_path)
        with lock:
            assert lock._fd is not None
        assert lock._fd is None

    def test_context_manager_raises_if_already_held(self, lock_path: Path) -> None:
        lock1 = RuntimeLock(lock_path)
        lock2 = RuntimeLock(lock_path)
        lock1.acquire("in_process")
        try:
            with pytest.raises(IsaacMCPError) as exc_info:
                with lock2:
                    pass
            assert exc_info.value.error_code == ErrorCodes.RUNTIME_LOCKED
        finally:
            lock1.release("in_process")

    def test_context_manager_releases_on_exception(self, lock_path: Path) -> None:
        """Lock is released even if the body raises."""
        lock = RuntimeLock(lock_path)
        with pytest.raises(RuntimeError):
            with lock:
                raise RuntimeError("oops")
        assert lock._fd is None


# ---------------------------------------------------------------------------
# Singleton behaviour (H1 fix)
# ---------------------------------------------------------------------------


class TestSingletonBehaviour:
    @pytest.fixture(autouse=True)
    def _reset(self, tmp_path: Path):
        """Redirect singleton to use a temp lockfile, reset before/after each test."""
        import isaac_mcp.config as _cfg

        # Patch IsaacMCPSettings so the singleton uses a tmp lock_path
        tmp_lock = tmp_path / "singleton-test.lock"
        original = _cfg.IsaacMCPSettings.from_env

        def patched_from_env():
            s = original()
            # Return a settings-like object with overridden lock_path
            s.lock_path = tmp_lock
            return s

        reset_runtime_lock_for_testing()
        with patch.object(_cfg.IsaacMCPSettings, "from_env", side_effect=patched_from_env):
            yield
        reset_runtime_lock_for_testing()

    def test_same_instance_on_repeat_calls(self):
        """get_runtime_lock() returns the same RuntimeLock object on repeat calls."""
        lock_a = get_runtime_lock()
        lock_b = get_runtime_lock()
        assert lock_a is lock_b

    def test_acquire_then_release_via_singleton_succeeds(self):
        """
        Acquire on first get_runtime_lock() call; release on a second (same) instance.
        This verifies that both callers share the same fd — the release does not
        short-circuit with 'lock not held'.
        """
        lock1 = get_runtime_lock()
        assert lock1.acquire("in_process")
        lock2 = get_runtime_lock()
        # Should be the same object; release succeeds (fd is not None)
        lock2.release("in_process")
        assert lock1._fd is None

    def test_reset_runtime_lock_for_testing_resets_state(self, tmp_path):
        """reset_runtime_lock_for_testing() causes the next call to return a fresh instance."""
        lock_before = get_runtime_lock()
        reset_runtime_lock_for_testing()
        lock_after = get_runtime_lock()
        assert lock_before is not lock_after

    def test_fd_close_if_open_closes_and_clears_fd(self, tmp_path):
        """_fd_close_if_open closes the fd and sets it to None."""
        tmp_lock = tmp_path / "fdclose-test.lock"
        lock = RuntimeLock(tmp_lock)
        lock.acquire("in_process")
        assert lock._fd is not None
        lock._fd_close_if_open()
        assert lock._fd is None

    def test_fd_close_if_open_noop_when_not_held(self, tmp_path):
        """_fd_close_if_open is a no-op when fd is None."""
        tmp_lock = tmp_path / "fdclose-noop.lock"
        lock = RuntimeLock(tmp_lock)
        assert lock._fd is None
        lock._fd_close_if_open()  # should not raise
        assert lock._fd is None


# ---------------------------------------------------------------------------
# force_release_train_subprocess (H4 fix)
# ---------------------------------------------------------------------------


class TestForceRelease:
    def test_removes_stale_lockfile_with_train_owner(self, lock_path: Path) -> None:
        """force_release_train_subprocess removes file when owner is train_subprocess:*."""
        lock_path.write_text("train_subprocess:99999\n99999\n")
        lock = RuntimeLock(lock_path)
        lock.force_release_train_subprocess()
        assert not lock_path.exists()

    def test_noop_when_owner_is_not_train_subprocess(self, lock_path: Path) -> None:
        """force_release_train_subprocess does not remove lockfile for other owners."""
        lock_path.write_text("in_process\n12345\n")
        lock = RuntimeLock(lock_path)
        lock.force_release_train_subprocess()
        assert lock_path.exists()

    def test_noop_when_lockfile_missing(self, lock_path: Path) -> None:
        """force_release_train_subprocess is safe when lockfile does not exist."""
        lock = RuntimeLock(lock_path)
        lock.force_release_train_subprocess()  # should not raise
