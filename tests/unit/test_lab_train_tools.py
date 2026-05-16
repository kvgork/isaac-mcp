"""
Unit tests for tools/lab_train_tools.py

Tests per tool:
- train_start: happy path, bad algo, bad extra_args, runtime locked (in_process), bad task
- train_start: bad device (invalid device string)
- train_status: happy path, unknown job_id
- train_stop: happy path, unknown job_id
- train_list: empty, with jobs
- play_start: happy path, bad algo, locked, bad task, empty checkpoint, traversal checkpoint
- play_start: bad device
- tb_metrics: happy path (mock TB), no event file, unknown job
- _validate_device: valid/invalid devices
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from isaac_mcp.utils.exceptions import IsaacMCPError
from isaac_mcp.utils.operation_result import ErrorCodes


@pytest.fixture(autouse=True)
def reset_trainer():
    """Reset module-level _trainer singleton between tests."""
    import isaac_mcp.tools.lab_train_tools as m

    m._trainer = None
    yield
    m._trainer = None


@pytest.fixture(autouse=True)
def reset_lock():
    """Reset runtime lock singleton between tests."""
    from isaac_mcp.bridge.runtime_lock import reset_runtime_lock_for_testing

    reset_runtime_lock_for_testing()
    yield
    reset_runtime_lock_for_testing()


@pytest.fixture()
def mock_trainer():
    trainer = MagicMock()
    with patch("isaac_mcp.tools.lab_train_tools._get_trainer", return_value=trainer):
        yield trainer


@pytest.fixture()
def mock_lock_free():
    """RuntimeLock singleton that reports no current owner (free) and always acquires."""
    lock = MagicMock()
    lock.current_owner.return_value = None
    lock.acquire.return_value = True
    lock.force_release_train_subprocess.return_value = None
    with patch("isaac_mcp.tools.lab_train_tools.get_runtime_lock", return_value=lock):
        yield lock


# ---------------------------------------------------------------------------
# _validate_device
# ---------------------------------------------------------------------------


class TestValidateDevice:
    def test_valid_cuda0(self):
        from isaac_mcp.tools.lab_train_tools import _validate_device

        assert _validate_device("cuda:0") is None

    def test_valid_cuda1(self):
        from isaac_mcp.tools.lab_train_tools import _validate_device

        assert _validate_device("cuda:1") is None

    def test_valid_cpu(self):
        from isaac_mcp.tools.lab_train_tools import _validate_device

        assert _validate_device("cpu") is None

    def test_invalid_gpu_no_index(self):
        from isaac_mcp.tools.lab_train_tools import _validate_device

        result = _validate_device("cuda")
        assert result is not None
        assert result.error_code == ErrorCodes.INVALID_PARAMETER

    def test_invalid_random_string(self):
        from isaac_mcp.tools.lab_train_tools import _validate_device

        result = _validate_device("GPU:0")
        assert result is not None
        assert result.error_code == ErrorCodes.INVALID_PARAMETER

    def test_invalid_empty(self):
        from isaac_mcp.tools.lab_train_tools import _validate_device

        result = _validate_device("")
        assert result is not None
        assert result.error_code == ErrorCodes.INVALID_PARAMETER


# ---------------------------------------------------------------------------
# train_start
# ---------------------------------------------------------------------------


class TestTrainStart:
    def test_happy_path(self, mock_trainer, mock_lock_free):
        from pathlib import Path

        from isaac_mcp.bridge.trainer_proc import TrainerJob

        fake_job = MagicMock(spec=TrainerJob)
        fake_job.job_id = "abc-123"
        fake_job.pid = 42
        fake_job.log_dir = Path("/tmp/abc-123")
        fake_job.cmd = ["python", "train.py"]
        mock_trainer.start_train.return_value = fake_job

        from isaac_mcp.tools.lab_train_tools import train_start

        result = train_start(task="Isaac-Cartpole-v0", algo="rsl_rl")
        assert result.success is True
        assert result.data["job_id"] == "abc-123"
        assert result.data["device"] == "cuda:0"

    def test_bad_task_name(self, mock_trainer, mock_lock_free):
        from isaac_mcp.tools.lab_train_tools import train_start

        result = train_start(task="bad task!!", algo="rsl_rl")
        assert result.success is False
        assert result.error_code == ErrorCodes.INVALID_PARAMETER

    def test_bad_algo(self, mock_trainer, mock_lock_free):
        from isaac_mcp.tools.lab_train_tools import train_start

        result = train_start(task="Isaac-Cartpole-v0", algo="invalid_algo")
        assert result.success is False
        assert result.error_code == ErrorCodes.INVALID_PARAMETER

    def test_bad_device(self, mock_trainer, mock_lock_free):
        from isaac_mcp.tools.lab_train_tools import train_start

        result = train_start(task="Isaac-Cartpole-v0", algo="rsl_rl", device="bad_device")
        assert result.success is False
        assert result.error_code == ErrorCodes.INVALID_PARAMETER

    def test_device_cpu_accepted(self, mock_trainer, mock_lock_free):
        from pathlib import Path

        from isaac_mcp.bridge.trainer_proc import TrainerJob

        fake_job = MagicMock(spec=TrainerJob)
        fake_job.job_id = "cpu-job"
        fake_job.pid = 55
        fake_job.log_dir = Path("/tmp/cpu-job")
        fake_job.cmd = []
        mock_trainer.start_train.return_value = fake_job

        from isaac_mcp.tools.lab_train_tools import train_start

        result = train_start(task="Isaac-Cartpole-v0", algo="rsl_rl", device="cpu")
        assert result.success is True
        assert result.data["device"] == "cpu"

    def test_extra_args_unknown_flag_rejected(self, mock_trainer, mock_lock_free):
        from isaac_mcp.tools.lab_train_tools import train_start

        result = train_start(
            task="Isaac-Cartpole-v0",
            algo="rsl_rl",
            extra_args=["--unknown_flag", "value"],
        )
        assert result.success is False
        assert result.error_code == ErrorCodes.INVALID_PARAMETER
        assert "extra_args" in (result.suggestions or [""])[0].lower()

    def test_extra_args_allowed_flag_accepted(self, mock_trainer, mock_lock_free):
        from pathlib import Path

        from isaac_mcp.bridge.trainer_proc import TrainerJob

        fake_job = MagicMock(spec=TrainerJob)
        fake_job.job_id = "xyz"
        fake_job.pid = 99
        fake_job.log_dir = Path("/tmp/xyz")
        fake_job.cmd = []
        mock_trainer.start_train.return_value = fake_job

        from isaac_mcp.tools.lab_train_tools import train_start

        result = train_start(
            task="Isaac-Cartpole-v0",
            algo="rsl_rl",
            extra_args=["--seed", "42", "--video"],
        )
        assert result.success is True

    def test_short_flag_rejected(self, mock_trainer, mock_lock_free):
        from isaac_mcp.tools.lab_train_tools import train_start

        result = train_start(
            task="Isaac-Cartpole-v0",
            algo="rsl_rl",
            extra_args=["-s", "42"],
        )
        assert result.success is False
        assert result.error_code == ErrorCodes.INVALID_PARAMETER

    def test_runtime_locked_by_in_process(self, mock_trainer):
        lock = MagicMock()
        lock.current_owner.return_value = "in_process"

        with patch("isaac_mcp.tools.lab_train_tools.get_runtime_lock", return_value=lock):
            from isaac_mcp.tools.lab_train_tools import train_start

            result = train_start(task="Isaac-Cartpole-v0", algo="rsl_rl")

        assert result.success is False
        assert result.error_code == ErrorCodes.RUNTIME_LOCKED

    def test_train_proc_failed(self, mock_trainer, mock_lock_free):
        mock_trainer.start_train.side_effect = IsaacMCPError(
            "script not found", error_code=ErrorCodes.TRAIN_PROC_FAILED
        )

        from isaac_mcp.tools.lab_train_tools import train_start

        result = train_start(task="Isaac-Cartpole-v0", algo="rsl_rl")
        assert result.success is False
        assert result.error_code == ErrorCodes.TRAIN_PROC_FAILED

    def test_unexpected_exception(self, mock_trainer, mock_lock_free):
        mock_trainer.start_train.side_effect = RuntimeError("unexpected crash")

        from isaac_mcp.tools.lab_train_tools import train_start

        result = train_start(task="Isaac-Cartpole-v0", algo="rsl_rl")
        assert result.success is False
        assert result.error_code == ErrorCodes.TRAIN_PROC_FAILED


# ---------------------------------------------------------------------------
# train_status
# ---------------------------------------------------------------------------


class TestTrainStatus:
    def test_happy_path(self, mock_trainer):
        mock_trainer.status.return_value = {
            "job_id": "abc",
            "running": True,
            "returncode": None,
            "log_path": "/tmp/abc",
            "latest_iteration": 100,
            "latest_reward": 0.5,
        }

        from isaac_mcp.tools.lab_train_tools import train_status

        result = train_status("abc")
        assert result.success is True
        assert result.data["running"] is True

    def test_unknown_job_id(self, mock_trainer):
        mock_trainer.status.side_effect = IsaacMCPError(
            "not found", error_code=ErrorCodes.TRAIN_PROC_NOT_FOUND
        )

        from isaac_mcp.tools.lab_train_tools import train_status

        result = train_status("no-such-job")
        assert result.success is False
        assert result.error_code == ErrorCodes.TRAIN_PROC_NOT_FOUND

    def test_unexpected_error(self, mock_trainer):
        mock_trainer.status.side_effect = RuntimeError("crash")

        from isaac_mcp.tools.lab_train_tools import train_status

        result = train_status("abc")
        assert result.success is False
        assert result.error_code == ErrorCodes.UNKNOWN_ERROR


# ---------------------------------------------------------------------------
# train_stop
# ---------------------------------------------------------------------------


class TestTrainStop:
    def test_happy_path(self, mock_trainer):
        mock_trainer.stop.return_value = {
            "job_id": "abc",
            "running": False,
            "returncode": -15,
            "log_path": "/tmp/abc",
            "latest_iteration": None,
            "latest_reward": None,
        }
        mock_job = MagicMock()
        mock_job.pid = 555
        mock_trainer._jobs = {"abc": mock_job}

        lock = MagicMock()
        lock.force_release_train_subprocess.return_value = None

        with patch("isaac_mcp.tools.lab_train_tools.get_runtime_lock", return_value=lock):
            from isaac_mcp.tools.lab_train_tools import train_stop

            result = train_stop("abc")

        assert result.success is True
        # H4 fix: force_release_train_subprocess should always be called
        lock.force_release_train_subprocess.assert_called_once()

    def test_unknown_job_id(self, mock_trainer):
        mock_trainer.stop.side_effect = IsaacMCPError(
            "not found", error_code=ErrorCodes.TRAIN_PROC_NOT_FOUND
        )
        mock_trainer._jobs = {}

        from isaac_mcp.tools.lab_train_tools import train_stop

        result = train_stop("no-such-job")
        assert result.success is False
        assert result.error_code == ErrorCodes.TRAIN_PROC_NOT_FOUND

    def test_unexpected_error(self, mock_trainer):
        mock_trainer.stop.side_effect = RuntimeError("crash")

        from isaac_mcp.tools.lab_train_tools import train_stop

        result = train_stop("abc")
        assert result.success is False
        assert result.error_code == ErrorCodes.UNKNOWN_ERROR


# ---------------------------------------------------------------------------
# train_list
# ---------------------------------------------------------------------------


class TestTrainList:
    def test_empty_list(self, mock_trainer):
        mock_trainer.list.return_value = []

        from isaac_mcp.tools.lab_train_tools import train_list

        result = train_list()
        assert result.success is True
        assert result.data["count"] == 0

    def test_with_jobs(self, mock_trainer):
        mock_trainer.list.return_value = [
            {"job_id": "a", "running": True},
            {"job_id": "b", "running": False},
        ]

        from isaac_mcp.tools.lab_train_tools import train_list

        result = train_list()
        assert result.success is True
        assert result.data["count"] == 2

    def test_unexpected_error(self, mock_trainer):
        mock_trainer.list.side_effect = RuntimeError("crash")

        from isaac_mcp.tools.lab_train_tools import train_list

        result = train_list()
        assert result.success is False
        assert result.error_code == ErrorCodes.UNKNOWN_ERROR


# ---------------------------------------------------------------------------
# play_start
# ---------------------------------------------------------------------------


class TestPlayStart:
    def test_happy_path(self, mock_trainer, mock_lock_free):
        from pathlib import Path

        from isaac_mcp.bridge.trainer_proc import TrainerJob

        fake_job = MagicMock(spec=TrainerJob)
        fake_job.job_id = "play-123"
        fake_job.pid = 88
        fake_job.log_dir = Path("/tmp/play-123")
        fake_job.cmd = ["python", "play.py"]
        mock_trainer.start_play.return_value = fake_job

        from isaac_mcp.tools.lab_train_tools import play_start

        result = play_start(
            task="Isaac-Cartpole-v0",
            algo="rsl_rl",
            checkpoint="/tmp/ckpt.pt",
        )
        assert result.success is True
        assert result.data["job_id"] == "play-123"
        assert result.data["device"] == "cuda:0"

    def test_bad_task_name(self, mock_trainer, mock_lock_free):
        from isaac_mcp.tools.lab_train_tools import play_start

        result = play_start(task="bad!!", algo="rsl_rl", checkpoint="/tmp/ckpt.pt")
        assert result.success is False
        assert result.error_code == ErrorCodes.INVALID_PARAMETER

    def test_bad_algo(self, mock_trainer, mock_lock_free):
        from isaac_mcp.tools.lab_train_tools import play_start

        result = play_start(task="Isaac-Cartpole-v0", algo="unknown", checkpoint="/tmp/ckpt.pt")
        assert result.success is False
        assert result.error_code == ErrorCodes.INVALID_PARAMETER

    def test_bad_device(self, mock_trainer, mock_lock_free):
        from isaac_mcp.tools.lab_train_tools import play_start

        result = play_start(
            task="Isaac-Cartpole-v0",
            algo="rsl_rl",
            checkpoint="/tmp/ckpt.pt",
            device="baddevice",
        )
        assert result.success is False
        assert result.error_code == ErrorCodes.INVALID_PARAMETER

    def test_empty_checkpoint(self, mock_trainer, mock_lock_free):
        from isaac_mcp.tools.lab_train_tools import play_start

        result = play_start(task="Isaac-Cartpole-v0", algo="rsl_rl", checkpoint="")
        assert result.success is False
        assert result.error_code == ErrorCodes.INVALID_PARAMETER

    def test_runtime_locked_by_in_process(self, mock_trainer):
        lock = MagicMock()
        lock.current_owner.return_value = "in_process"

        with patch("isaac_mcp.tools.lab_train_tools.get_runtime_lock", return_value=lock):
            from isaac_mcp.tools.lab_train_tools import play_start

            result = play_start(
                task="Isaac-Cartpole-v0",
                algo="rsl_rl",
                checkpoint="/tmp/ckpt.pt",
            )

        assert result.success is False
        assert result.error_code == ErrorCodes.RUNTIME_LOCKED

    def test_unexpected_exception(self, mock_trainer, mock_lock_free):
        mock_trainer.start_play.side_effect = RuntimeError("crash")

        from isaac_mcp.tools.lab_train_tools import play_start

        result = play_start(task="Isaac-Cartpole-v0", algo="rsl_rl", checkpoint="/tmp/ckpt.pt")
        assert result.success is False
        assert result.error_code == ErrorCodes.TRAIN_PROC_FAILED

    def test_traversal_checkpoint_rejected(self, mock_trainer, mock_lock_free):
        """H3 fix: checkpoint paths with '..' or relative paths are rejected."""
        from isaac_mcp.tools.lab_train_tools import play_start

        # Directory traversal attack
        result = play_start(
            task="Isaac-Cartpole-v0",
            algo="rsl_rl",
            checkpoint="../etc/passwd",
        )
        assert result.success is False
        assert result.error_code == ErrorCodes.INVALID_PARAMETER

        # Relative path (not starting with '/')
        result2 = play_start(
            task="Isaac-Cartpole-v0",
            algo="rsl_rl",
            checkpoint="relative/foo.pt",
        )
        assert result2.success is False
        assert result2.error_code == ErrorCodes.INVALID_PARAMETER


# ---------------------------------------------------------------------------
# tb_metrics
# ---------------------------------------------------------------------------


class TestTbMetrics:
    def test_happy_path(self, mock_trainer, tmp_path):

        mock_job = MagicMock()
        mock_job.log_dir = tmp_path
        mock_trainer._jobs = {"job-1": mock_job}

        # Create a fake event file
        event_file = tmp_path / "events.out.tfevents.1.host"
        event_file.write_bytes(b"")

        with (
            patch("isaac_mcp.tools.lab_train_tools.latest_event_file", return_value=event_file),
            patch(
                "isaac_mcp.tools.lab_train_tools.scrape_scalars",
                return_value={"Train/Reward": [(100, 0.5), (200, 0.8)]},
            ),
        ):
            from isaac_mcp.tools.lab_train_tools import tb_metrics

            result = tb_metrics("job-1")

        assert result.success is True
        assert "Train/Reward" in result.data["scalars"]

    def test_no_event_file(self, mock_trainer, tmp_path):
        mock_job = MagicMock()
        mock_job.log_dir = tmp_path
        mock_trainer._jobs = {"job-1": mock_job}

        with patch("isaac_mcp.tools.lab_train_tools.latest_event_file", return_value=None):
            from isaac_mcp.tools.lab_train_tools import tb_metrics

            result = tb_metrics("job-1")

        assert result.success is False
        assert result.error_code == ErrorCodes.TB_LOG_NOT_FOUND

    def test_unknown_job(self, mock_trainer):
        mock_trainer._jobs = {}

        from isaac_mcp.tools.lab_train_tools import tb_metrics

        result = tb_metrics("no-such-job")
        assert result.success is False
        assert result.error_code == ErrorCodes.TRAIN_PROC_NOT_FOUND

    def test_with_tag_filter(self, mock_trainer, tmp_path):
        mock_job = MagicMock()
        mock_job.log_dir = tmp_path
        mock_trainer._jobs = {"job-1": mock_job}

        event_file = tmp_path / "events.out.tfevents.1.host"
        event_file.write_bytes(b"")

        with (
            patch("isaac_mcp.tools.lab_train_tools.latest_event_file", return_value=event_file),
            patch(
                "isaac_mcp.tools.lab_train_tools.scrape_scalars",
                return_value={"Train/Reward": [(1, 0.5)]},
            ) as mock_scrape,
        ):
            from isaac_mcp.tools.lab_train_tools import tb_metrics

            result = tb_metrics("job-1", tags=["Train/Reward"])

        # Verify scrape_scalars was called with the tag filter
        mock_scrape.assert_called_once_with(event_file, tags=["Train/Reward"], max_points=200)
        assert result.success is True

    def test_unexpected_error(self, mock_trainer):
        mock_trainer._jobs = MagicMock()
        mock_trainer._jobs.get.side_effect = RuntimeError("crash")

        from isaac_mcp.tools.lab_train_tools import tb_metrics

        result = tb_metrics("job-1")
        assert result.success is False
        assert result.error_code == ErrorCodes.UNKNOWN_ERROR
