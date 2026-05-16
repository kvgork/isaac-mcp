"""
TrainerProc — subprocess wrapper for Isaac Lab train.py / play.py.

Manages lifecycle of RL training/playback jobs:
- Spawns subprocess.Popen with a new session (start_new_session=True)
- Routes stdout/stderr to <log_root>/<job_id>/{stdout,stderr}.log
- Tracks job state in a dict keyed by job_id (uuid4)
- stop() sends SIGTERM to the process group, then SIGKILL if needed
- status() includes latest TB metrics via TensorBoardScraper (best-effort)
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from isaac_mcp.bridge.tensorboard_scraper import latest_event_file, scrape_scalars
from isaac_mcp.utils.exceptions import IsaacMCPError
from isaac_mcp.utils.logger import get_logger
from isaac_mcp.utils.operation_result import ErrorCodes

_logger = get_logger("bridge.trainer_proc")


@dataclass
class TrainerJob:
    """Represents a single train.py / play.py subprocess job."""

    job_id: str
    pid: int
    cmd: list[str]
    log_dir: Path
    started_at: float
    proc: subprocess.Popen | None = field(default=None, repr=False)


class TrainerProc:
    """
    Manages Isaac Lab training subprocesses.

    Usage::

        trainer = TrainerProc(
            lab_workspace=Path("/home/user/IsaacLab"),
            log_root=Path("/home/user/isaac-mcp-logs"),
        )
        job = trainer.start_train("Isaac-Cartpole-v0", "rsl_rl", num_envs=4096,
                                  max_iterations=1500, headless=True, extra_args=[])
        trainer.status(job.job_id)
        trainer.stop(job.job_id)
    """

    def __init__(self, lab_workspace: Path, log_root: Path) -> None:
        self._lab_workspace = lab_workspace
        self._log_root = log_root
        self._jobs: dict[str, TrainerJob] = {}

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _script_path(self, algo: str, mode: str) -> Path:
        """Return path to train.py or play.py for the given algo."""
        return self._lab_workspace / "scripts" / "reinforcement_learning" / algo / f"{mode}.py"

    def _make_job_id(self) -> str:
        return str(uuid.uuid4())

    def _prepare_log_dir(self, job_id: str) -> Path:
        log_dir = self._log_root / job_id
        log_dir.mkdir(parents=True, exist_ok=True)
        return log_dir

    def _spawn(self, cmd: list[str], log_dir: Path) -> subprocess.Popen:
        """Spawn the subprocess with stdout/stderr redirected to logfiles."""
        stdout_path = log_dir / "stdout.log"
        stderr_path = log_dir / "stderr.log"

        stdout_f = open(stdout_path, "w", buffering=1)  # line-buffered  # noqa: SIM115
        stderr_f = open(stderr_path, "w", buffering=1)  # line-buffered  # noqa: SIM115

        proc = subprocess.Popen(
            cmd,
            stdout=stdout_f,
            stderr=stderr_f,
            start_new_session=True,
        )
        return proc

    def _get_job(self, job_id: str) -> TrainerJob:
        try:
            return self._jobs[job_id]
        except KeyError as _exc:
            raise IsaacMCPError(
                message=f"Job '{job_id}' not found",
                error_code=ErrorCodes.TRAIN_PROC_NOT_FOUND,
                suggestions=[
                    "List known jobs with isaac_lab__train_list",
                    f"Job id '{job_id}' was not started in this session",
                ],
            ) from _exc

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def start_train(
        self,
        task: str,
        algo: str,
        num_envs: int,
        max_iterations: int,
        headless: bool,
        extra_args: list[str],
    ) -> TrainerJob:
        """
        Launch train.py as a subprocess.

        Returns:
            TrainerJob with job_id, pid, cmd, log_dir.

        Raises:
            IsaacMCPError(TRAIN_PROC_FAILED): If script does not exist or Popen fails.
        """
        script = self._script_path(algo, "train")
        if not script.exists():
            raise IsaacMCPError(
                message=f"Training script not found: {script}",
                error_code=ErrorCodes.TRAIN_PROC_FAILED,
                suggestions=[
                    "Set ISAAC_MCP_LAB_WORKSPACE to your IsaacLab clone path",
                    f"Expected: {script}",
                    "Ensure IsaacLab is installed via scripts/install_isaac_lab.sh",
                ],
            )

        job_id = self._make_job_id()
        log_dir = self._prepare_log_dir(job_id)

        cmd = [
            sys.executable,
            str(script),
            "--task",
            task,
            "--num_envs",
            str(num_envs),
            "--max_iterations",
            str(max_iterations),
            *(["--headless"] if headless else []),
            *extra_args,
        ]

        try:
            proc = self._spawn(cmd, log_dir)
        except Exception as exc:
            raise IsaacMCPError(
                message=f"Failed to start training subprocess: {exc}",
                error_code=ErrorCodes.TRAIN_PROC_FAILED,
                suggestions=[
                    "Check that python is in PATH",
                    f"Script path: {script}",
                ],
            ) from exc

        job = TrainerJob(
            job_id=job_id,
            pid=proc.pid,
            cmd=cmd,
            log_dir=log_dir,
            started_at=time.time(),
            proc=proc,
        )
        self._jobs[job_id] = job
        _logger.info(f"Started training job {job_id}", pid=proc.pid)
        return job

    def start_play(
        self,
        task: str,
        algo: str,
        checkpoint: str,
        num_envs: int,
        headless: bool,
    ) -> TrainerJob:
        """
        Launch play.py as a subprocess.

        Returns:
            TrainerJob with job_id, pid, cmd, log_dir.

        Raises:
            IsaacMCPError(TRAIN_PROC_FAILED): If script does not exist or Popen fails.
        """
        script = self._script_path(algo, "play")
        if not script.exists():
            raise IsaacMCPError(
                message=f"Play script not found: {script}",
                error_code=ErrorCodes.TRAIN_PROC_FAILED,
                suggestions=[
                    "Set ISAAC_MCP_LAB_WORKSPACE to your IsaacLab clone path",
                    f"Expected: {script}",
                ],
            )

        job_id = self._make_job_id()
        log_dir = self._prepare_log_dir(job_id)

        cmd = [
            sys.executable,
            str(script),
            "--task",
            task,
            "--num_envs",
            str(num_envs),
            *(["--headless"] if headless else []),
            "--checkpoint",
            checkpoint,
        ]

        try:
            proc = self._spawn(cmd, log_dir)
        except Exception as exc:
            raise IsaacMCPError(
                message=f"Failed to start play subprocess: {exc}",
                error_code=ErrorCodes.TRAIN_PROC_FAILED,
                suggestions=["Check that python is in PATH"],
            ) from exc

        job = TrainerJob(
            job_id=job_id,
            pid=proc.pid,
            cmd=cmd,
            log_dir=log_dir,
            started_at=time.time(),
            proc=proc,
        )
        self._jobs[job_id] = job
        _logger.info(f"Started play job {job_id}", pid=proc.pid)
        return job

    def status(self, job_id: str) -> dict[str, Any]:
        """
        Return status of a job.

        Returns dict with:
        - running: bool
        - returncode: int | None
        - log_path: str
        - latest_iteration: int | None
        - latest_reward: float | None

        Raises:
            IsaacMCPError(TRAIN_PROC_NOT_FOUND): if job_id unknown.
        """
        job = self._get_job(job_id)

        proc = job.proc
        running = False
        returncode = None
        if proc is not None:
            returncode = proc.poll()
            running = returncode is None

        # Best-effort TB scraping
        latest_iteration: int | None = None
        latest_reward: float | None = None
        try:
            event_file = latest_event_file(job.log_dir)
            if event_file is not None:
                scalars = scrape_scalars(event_file, tags=None, max_points=10)
                for tag, pts in scalars.items():
                    if pts:
                        last_step, last_val = pts[-1]
                        if latest_iteration is None:
                            latest_iteration = last_step
                        tag_lower = tag.lower()
                        if "reward" in tag_lower or "return" in tag_lower:
                            latest_reward = last_val
        except Exception as exc:
            _logger.debug(f"TB scrape failed for job {job_id}", error=str(exc))

        return {
            "job_id": job_id,
            "running": running,
            "returncode": returncode,
            "log_path": str(job.log_dir),
            "cmd": job.cmd,
            "started_at": job.started_at,
            "latest_iteration": latest_iteration,
            "latest_reward": latest_reward,
        }

    def stop(self, job_id: str, timeout: float = 30.0) -> dict[str, Any]:
        """
        Stop a running job.

        Sends SIGTERM to the process group, waits up to *timeout* seconds,
        then sends SIGKILL if still running.

        Returns:
            Status dict after stop attempt.

        Raises:
            IsaacMCPError(TRAIN_PROC_NOT_FOUND): if job_id unknown.
        """
        job = self._get_job(job_id)

        proc = job.proc
        if proc is None:
            return self.status(job_id)

        if proc.poll() is not None:
            # Already finished
            return self.status(job_id)

        try:
            pgid = os.getpgid(proc.pid)
            os.killpg(pgid, 15)  # SIGTERM
            _logger.info(f"Sent SIGTERM to process group {pgid}", job_id=job_id)
        except ProcessLookupError:
            pass
        except OSError as exc:
            _logger.warning(f"Error sending SIGTERM for job {job_id}", error=str(exc))

        # Wait for process to exit
        try:
            proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            _logger.warning(f"Job {job_id} did not exit within {timeout}s; sending SIGKILL")
            try:
                pgid = os.getpgid(proc.pid)
                os.killpg(pgid, 9)  # SIGKILL
            except (ProcessLookupError, OSError):
                pass
            try:
                proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                pass

        return self.status(job_id)

    def list(self) -> list[dict[str, Any]]:
        """Return a list of status dicts for all known jobs."""
        results = []
        for job_id in list(self._jobs.keys()):
            try:
                results.append(self.status(job_id))
            except IsaacMCPError:
                pass
        return results
