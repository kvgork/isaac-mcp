"""
Isaac Lab training subprocess tools.

Tools:
- train_start(task, algo, ...)   — launch train.py subprocess
- train_status(job_id)           — check job status + TB metrics
- train_stop(job_id, timeout)    — send SIGTERM/SIGKILL
- train_list()                   — list all known jobs
- play_start(task, algo, ckpt)   — launch play.py subprocess
- tb_metrics(job_id, tags, ...)  — read TensorBoard scalar series

Security:
- validate_task_name on every task arg
- extra_args filtered against an allowlist of known Isaac Lab flags
- validate_algo: must be in {"rsl_rl", "rl_games", "sb3", "skrl"}
- validate_device: must match ^(cuda:\\d+|cpu)$
- RuntimeLock: train_start checks lock and rejects if in_process app is running
- play_start: checkpoint path validated by validate_safe_file_path
"""

from __future__ import annotations

import re

from isaac_mcp.bridge.runtime_lock import get_runtime_lock
from isaac_mcp.bridge.tensorboard_scraper import latest_event_file, scrape_scalars
from isaac_mcp.bridge.trainer_proc import TrainerProc
from isaac_mcp.config import IsaacMCPSettings
from isaac_mcp.utils.exceptions import IsaacMCPError
from isaac_mcp.utils.logger import get_logger
from isaac_mcp.utils.operation_result import (
    ErrorCodes,
    OperationResult,
    error_result,
    success_result,
)
from isaac_mcp.utils.validators import validate_safe_file_path, validate_task_name

_logger = get_logger("tools.lab_train")

# Module-level singleton
_trainer: TrainerProc | None = None

# Allowlisted extra_args flags for train_start / play_start
_ALLOWED_FLAGS: frozenset[str] = frozenset(
    [
        "--seed",
        "--video",
        "--video_length",
        "--video_interval",
        "--logger",
        "--log_interval",
        "--save_interval",
        "--enable_cameras",
        "--load_run",
        "--load_checkpoint",
        "--checkpoint",
        "--resume",
    ]
)

_VALID_ALGOS: frozenset[str] = frozenset(["rsl_rl", "rl_games", "sb3", "skrl"])


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _get_trainer() -> TrainerProc:
    global _trainer
    if _trainer is None:
        settings = IsaacMCPSettings.from_env()
        _trainer = TrainerProc(
            lab_workspace=settings.lab_workspace,
            log_root=settings.train_log_root,
        )
    return _trainer


def _validate_algo(algo: str) -> OperationResult | None:
    """Return error_result if algo is invalid, else None."""
    if algo not in _VALID_ALGOS:
        return error_result(
            f"Invalid algorithm '{algo}' — must be one of {sorted(_VALID_ALGOS)}",
            error_code=ErrorCodes.INVALID_PARAMETER,
            suggestions=[f"Use one of: {', '.join(sorted(_VALID_ALGOS))}"],
        )
    return None


def _validate_device(device: str) -> OperationResult | None:
    """Return error_result if device is invalid, else None."""
    if not re.match(r"^(cuda:\d+|cpu)$", device):
        return error_result(
            f"Invalid device '{device}' — must match cuda:<N> or 'cpu'",
            error_code=ErrorCodes.INVALID_PARAMETER,
            suggestions=["Use 'cuda:0', 'cuda:1', or 'cpu'"],
        )
    return None


def _validate_extra_args(extra_args: list[str]) -> OperationResult | None:
    """
    Validate extra_args against the allowlist.

    Flags must start with '--'. Values following flags are accepted.
    Any unrecognised flag returns an error_result.
    """
    i = 0
    while i < len(extra_args):
        arg = extra_args[i]
        if arg.startswith("--"):
            if arg not in _ALLOWED_FLAGS:
                return error_result(
                    f"Flag '{arg}' is not in the allowed extra_args list",
                    error_code=ErrorCodes.INVALID_PARAMETER,
                    suggestions=[
                        "extra_args may only contain known Isaac Lab flags",
                        f"Allowed flags: {', '.join(sorted(_ALLOWED_FLAGS))}",
                    ],
                )
        elif arg.startswith("-") and not arg.startswith("--"):
            # Short flags not supported
            return error_result(
                f"Short flag '{arg}' is not allowed — use long form (--flag)",
                error_code=ErrorCodes.INVALID_PARAMETER,
                suggestions=["Use long-form flags only, e.g. --seed instead of -s"],
            )
        # Values (non-flag args) following a flag are accepted as-is
        i += 1
    return None


# ---------------------------------------------------------------------------
# Tools
# ---------------------------------------------------------------------------


def train_start(
    task: str,
    algo: str,
    num_envs: int = 4096,
    max_iterations: int = 1500,
    headless: bool = True,
    device: str = "cuda:0",
    extra_args: list[str] | tuple[str, ...] = (),
) -> OperationResult:
    """
    Launch an Isaac Lab train.py subprocess.

    Acquires the RuntimeLock. Rejects if an in-process SimulationApp is running.

    Args:
        task: Gymnasium task id.
        algo: RL algorithm: one of rsl_rl, rl_games, sb3, skrl.
        num_envs: Number of parallel environments (default 4096).
        max_iterations: Training iterations (default 1500).
        headless: Run headless (default True).
        device: Compute device, e.g. 'cuda:0' or 'cpu' (default 'cuda:0').
        extra_args: Additional CLI args (allowlist-filtered).

    Returns:
        OperationResult with job_id and log_path.
    """
    # Validate task
    try:
        validate_task_name(task)
    except IsaacMCPError as exc:
        return error_result(exc.message, error_code=exc.error_code, suggestions=exc.suggestions)

    # Validate algo
    if (err := _validate_algo(algo)) is not None:
        return err

    # Validate device
    if (err := _validate_device(device)) is not None:
        return err

    # Validate extra_args
    extra_list = list(extra_args)
    if (err := _validate_extra_args(extra_list)) is not None:
        return err

    # Check RuntimeLock — reject if in-process app is running
    lock = get_runtime_lock()
    owner = lock.current_owner()
    if owner == "in_process":
        return error_result(
            "Cannot start training: in-process SimulationApp is running",
            error_code=ErrorCodes.RUNTIME_LOCKED,
            suggestions=[
                "Shut down the simulator first with isaac_sim__shutdown",
                "Training subprocess cannot coexist with in-process SimulationApp",
            ],
        )

    try:
        trainer = _get_trainer()
        job = trainer.start_train(
            task=task,
            algo=algo,
            num_envs=num_envs,
            max_iterations=max_iterations,
            headless=headless,
            extra_args=extra_list,
        )
    except IsaacMCPError as exc:
        return error_result(exc.message, error_code=exc.error_code, suggestions=exc.suggestions)
    except Exception as exc:
        _logger.exception("train_start failed", error=str(exc))
        return error_result(f"Unexpected error: {exc}", error_code=ErrorCodes.TRAIN_PROC_FAILED)

    # Acquire lock on behalf of the new subprocess
    lock.acquire(f"train_subprocess:{job.pid}")

    return success_result(
        {
            "job_id": job.job_id,
            "pid": job.pid,
            "log_path": str(job.log_dir),
            "cmd": job.cmd,
            "task": task,
            "algo": algo,
            "device": device,
        }
    )


def train_status(job_id: str) -> OperationResult:
    """
    Return status of a training job.

    Args:
        job_id: Job identifier returned by train_start.

    Returns:
        OperationResult with running, returncode, log_path, latest_iteration, latest_reward.
    """
    try:
        trainer = _get_trainer()
        status = trainer.status(job_id)
        return success_result(status)
    except IsaacMCPError as exc:
        return error_result(exc.message, error_code=exc.error_code, suggestions=exc.suggestions)
    except Exception as exc:
        _logger.exception("train_status failed", error=str(exc))
        return error_result(f"Unexpected error: {exc}", error_code=ErrorCodes.UNKNOWN_ERROR)


def train_stop(job_id: str, timeout: float = 30.0) -> OperationResult:
    """
    Stop a running training job.

    Sends SIGTERM, waits up to *timeout* seconds, then SIGKILL.
    Releases the RuntimeLock after stopping.

    After SIGKILL the subprocess fd is gone; the kernel flock is released
    automatically.  We call force_release_train_subprocess() unconditionally
    so the stale lockfile is removed even when the PID is no longer alive
    (current_owner() returns None for dead PIDs, which would cause the old
    owner-check branch to be skipped and leave a stale file on disk — H4 fix).

    Args:
        job_id: Job identifier.
        timeout: Seconds to wait before SIGKILL (default 30).

    Returns:
        OperationResult with final job status.
    """
    try:
        trainer = _get_trainer()
        status = trainer.stop(job_id, timeout=timeout)

        # Release the runtime lock.
        # Use force_release_train_subprocess() so the lockfile is cleaned up
        # even when the process was SIGKILLed (dead PID → current_owner()=None,
        # old branch would silently skip the release).
        lock = get_runtime_lock()
        lock.force_release_train_subprocess()

        return success_result({**status, "message": "Job stopped"})
    except IsaacMCPError as exc:
        return error_result(exc.message, error_code=exc.error_code, suggestions=exc.suggestions)
    except Exception as exc:
        _logger.exception("train_stop failed", error=str(exc))
        return error_result(f"Unexpected error: {exc}", error_code=ErrorCodes.UNKNOWN_ERROR)


def train_list() -> OperationResult:
    """
    List all known training jobs and their status.

    Returns:
        OperationResult with {"jobs": [...], "count": N}.
    """
    try:
        trainer = _get_trainer()
        jobs = trainer.list()
        return success_result({"jobs": jobs, "count": len(jobs)})
    except Exception as exc:
        _logger.exception("train_list failed", error=str(exc))
        return error_result(f"Unexpected error: {exc}", error_code=ErrorCodes.UNKNOWN_ERROR)


def play_start(
    task: str,
    algo: str,
    checkpoint: str,
    num_envs: int = 32,
    headless: bool = True,
    device: str = "cuda:0",
) -> OperationResult:
    """
    Launch an Isaac Lab play.py subprocess to run a trained policy.

    The checkpoint path is validated by validate_safe_file_path so that
    relative paths and directory-traversal attempts ("../etc/passwd") are
    rejected before reaching the subprocess.

    Args:
        task: Gymnasium task id.
        algo: RL algorithm.
        checkpoint: Absolute path to checkpoint file (must be under $HOME, /tmp,
                    or $ISAAC_ASSETS_ROOT; no ".." components allowed).
        num_envs: Number of parallel environments (default 32).
        headless: Run headless (default True).
        device: Compute device, e.g. 'cuda:0' or 'cpu' (default 'cuda:0').

    Returns:
        OperationResult with job_id and log_path.
    """
    try:
        validate_task_name(task)
    except IsaacMCPError as exc:
        return error_result(exc.message, error_code=exc.error_code, suggestions=exc.suggestions)

    if (err := _validate_algo(algo)) is not None:
        return err

    # Validate device
    if (err := _validate_device(device)) is not None:
        return err

    if not checkpoint:
        return error_result(
            "checkpoint must not be empty",
            error_code=ErrorCodes.INVALID_PARAMETER,
            suggestions=["Provide the path to a checkpoint file"],
        )

    # H3 fix: validate the checkpoint path for traversal / relative-path attacks.
    try:
        validate_safe_file_path(checkpoint, "checkpoint")
    except IsaacMCPError as e:
        return error_result(e.message, error_code=e.error_code, suggestions=e.suggestions)

    # Check RuntimeLock
    lock = get_runtime_lock()
    owner = lock.current_owner()
    if owner == "in_process":
        return error_result(
            "Cannot start play: in-process SimulationApp is running",
            error_code=ErrorCodes.RUNTIME_LOCKED,
            suggestions=["Shut down the simulator first with isaac_sim__shutdown"],
        )

    try:
        trainer = _get_trainer()
        job = trainer.start_play(
            task=task,
            algo=algo,
            checkpoint=checkpoint,
            num_envs=num_envs,
            headless=headless,
        )
    except IsaacMCPError as exc:
        return error_result(exc.message, error_code=exc.error_code, suggestions=exc.suggestions)
    except Exception as exc:
        _logger.exception("play_start failed", error=str(exc))
        return error_result(f"Unexpected error: {exc}", error_code=ErrorCodes.TRAIN_PROC_FAILED)

    lock.acquire(f"train_subprocess:{job.pid}")

    return success_result(
        {
            "job_id": job.job_id,
            "pid": job.pid,
            "log_path": str(job.log_dir),
            "cmd": job.cmd,
            "task": task,
            "algo": algo,
            "checkpoint": checkpoint,
            "device": device,
        }
    )


def tb_metrics(
    job_id: str,
    tags: list[str] | tuple[str, ...] = (),
    max_points: int = 200,
) -> OperationResult:
    """
    Read TensorBoard scalar series for a training job.

    Args:
        job_id: Job identifier.
        tags: Tag names to extract (empty = all tags).
        max_points: Maximum data points per tag (default 200).

    Returns:
        OperationResult with {"scalars": {tag: [(step, value), ...]}}.
    """
    try:
        trainer = _get_trainer()
        job = trainer._jobs.get(job_id)
        if job is None:
            return error_result(
                f"Job '{job_id}' not found",
                error_code=ErrorCodes.TRAIN_PROC_NOT_FOUND,
                suggestions=["List known jobs with isaac_lab__train_list"],
            )

        log_dir = job.log_dir
        event_file = latest_event_file(log_dir)
        if event_file is None:
            return error_result(
                f"No TensorBoard event file found in {log_dir}",
                error_code=ErrorCodes.TB_LOG_NOT_FOUND,
                suggestions=[
                    "Training may not have started writing TB logs yet",
                    "Wait a few iterations and retry",
                ],
            )

        tags_list = list(tags) if tags else None
        scalars = scrape_scalars(event_file, tags=tags_list, max_points=max_points)
        return success_result(
            {
                "job_id": job_id,
                "event_file": str(event_file),
                "scalars": scalars,
                "tag_count": len(scalars),
            }
        )
    except IsaacMCPError as exc:
        return error_result(exc.message, error_code=exc.error_code, suggestions=exc.suggestions)
    except Exception as exc:
        _logger.exception("tb_metrics failed", error=str(exc))
        return error_result(f"Unexpected error: {exc}", error_code=ErrorCodes.UNKNOWN_ERROR)
