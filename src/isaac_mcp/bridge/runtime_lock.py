"""
Runtime lock — filesystem mutex for the Isaac Sim / training subprocess mutex.

Prevents in-process SimulationApp tools from running concurrently with a
train.py subprocess that also owns Isaac Sim.

Uses fcntl.flock with LOCK_NB (non-blocking) so the acquire call is always
instant (never hangs).

Owner string convention:
  "in_process"               — MCP server's in-process SimulationApp
  "train_subprocess:<pid>"   — a train.py subprocess launched by isaac_lab__train_start
"""

from __future__ import annotations

import fcntl
import logging
import os
from pathlib import Path

_logger = logging.getLogger("isaac_mcp.bridge.runtime_lock")


class RuntimeLock:
    """
    Filesystem-backed mutex for the Isaac Sim runtime.

    Usage (explicit)::

        lock = RuntimeLock(Path("/tmp/isaac-mcp.lock"))
        if lock.acquire("in_process"):
            try:
                ...
            finally:
                lock.release("in_process")

    Usage (context-manager — always acquires as "in_process")::

        with lock:
            ...
    """

    def __init__(self, lock_path: Path) -> None:
        self._lock_path = lock_path
        self._fd: int | None = None
        self._cm_owner: str = "in_process"

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def acquire(self, owner: str) -> bool:
        """
        Try to acquire the lock for *owner*.

        Returns True if acquired, False if already held by another process.
        Never blocks.

        On success, writes ``owner\\npid\\n`` to the lockfile so
        current_owner() can read it.
        """
        lock_path = self._lock_path

        try:
            fd = os.open(str(lock_path), os.O_WRONLY | os.O_CREAT, 0o600)
        except OSError as exc:
            _logger.error("Cannot open lockfile %s: %s", lock_path, exc)
            return False

        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            os.close(fd)
            _logger.debug("Lock %s is held by another process", lock_path)
            return False
        except OSError as exc:
            os.close(fd)
            _logger.error("flock error on %s: %s", lock_path, exc)
            return False

        # We hold the lock — write owner info
        try:
            os.ftruncate(fd, 0)
            os.lseek(fd, 0, os.SEEK_SET)
            content = f"{owner}\n{os.getpid()}\n"
            os.write(fd, content.encode())
        except OSError as exc:
            _logger.warning("Could not write owner to lockfile: %s", exc)

        self._fd = fd
        _logger.debug("Acquired runtime lock as %s", owner)
        return True

    def release(self, owner: str) -> None:
        """
        Release the lock held by *owner*.

        If the lock is not currently held by this instance, logs a warning
        and returns without error.
        """
        if self._fd is None:
            _logger.warning("release(%s) called but lock is not held by this instance", owner)
            return

        try:
            fcntl.flock(self._fd, fcntl.LOCK_UN)
        except OSError as exc:
            _logger.warning("Error unlocking: %s", exc)

        try:
            os.close(self._fd)
        except OSError:
            pass

        self._fd = None

        # Remove lockfile on clean release so current_owner() returns None
        try:
            self._lock_path.unlink(missing_ok=True)
        except OSError as exc:
            _logger.debug("Could not remove lockfile: %s", exc)

        _logger.debug("Released runtime lock (was %s)", owner)

    def current_owner(self) -> str | None:
        """
        Return the owner string written when the lock was last acquired,
        or None if:
        - the lockfile does not exist, or
        - the PID recorded in the lockfile is no longer alive (stale lock).
        """
        try:
            content = self._lock_path.read_text()
        except FileNotFoundError:
            return None
        except OSError:
            return None

        lines = content.strip().splitlines()
        if not lines:
            return None

        owner = lines[0].strip() if lines else None
        pid_str = lines[1].strip() if len(lines) > 1 else None

        if pid_str:
            try:
                pid = int(pid_str)
                # os.kill(pid, 0) raises ProcessLookupError if PID is gone,
                # PermissionError if alive but we lack permission (still alive)
                os.kill(pid, 0)
            except ProcessLookupError:
                _logger.debug("Stale lock: PID %s is no longer alive", pid_str)
                return None
            except (ValueError, OSError):
                # PermissionError → PID is alive; other OSError → assume alive
                pass

        return owner

    # ------------------------------------------------------------------
    # Context-manager support (acquires as "in_process")
    # ------------------------------------------------------------------

    def __enter__(self) -> RuntimeLock:
        if not self.acquire(self._cm_owner):
            from isaac_mcp.utils.exceptions import IsaacMCPError
            from isaac_mcp.utils.operation_result import ErrorCodes

            current = self.current_owner()
            raise IsaacMCPError(
                message=f"Cannot acquire runtime lock — currently held by {current!r}",
                error_code=ErrorCodes.RUNTIME_LOCKED,
                suggestions=[
                    "Stop the training job with isaac_lab__train_stop first",
                    f"Current lock owner: {current}",
                ],
            )
        return self

    def __exit__(self, *exc: object) -> None:
        self.release(self._cm_owner)
