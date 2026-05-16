"""
Unit tests for tools/lab_train_tools.py

Tests per tool:
- train_start: happy path, bad algo, bad extra_args, runtime locked (in_process), bad task
- train_status: happy path, unknown job_id
- train_stop: happy path, unknown job_id
- train_list: empty, with jobs
- play_start: happy path, bad algo, locked, bad task, empty checkpoint
- tb_metrics: happy path (mock TB), no event file, unknown job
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


@pytest.fixture()
def mock_trainer():
    trainer = MagicMock()
    with patch("isaac_mcp.tools.lab_train_tools._get_trainer", return_value=trainer):
        yield trainer


@pytest.fixture()
def mock_lock_free():
    lock = MagicMock()
    lock.current_owner.return_value = None
    lock.acquire.return_value = True
    with patch("isaac_mcp.tools.lab_train_tools._get_lock", return_value=lock):
        yield lock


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

        with patch("isaac_mcp.tools.lab_train_tools._get_lock", return_value=lock):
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
        # _jobs access for pid retrieval
        mock_job = MagicMock()
        mock_job.pid = 555
        mock_trainer._jobs = {"abc": mock_job}

        lock = MagicMock()
        lock.current_owner.return_value = "train_subprocess:555"

        with patch("isaac_mcp.tools.lab_train_tools._get_lock", return_value=lock):
            from isaac_mcp.tools.lab_train_tools import train_stop

            result = train_stop("abc")

        assert result.success is True
        lock.release.assert_called()

    def test_unknown_job_id(self, mock_trainer):
        mock_trainer.stop.side_effect = IsaacMCPError(
            "not found", error_code=ErrorCodes.TRAIN_PROC_NOT_FOUND
        )
        mock_trainer._jobs = {}

        from isaac_mcp.tools.lab_train_tools import train_stop

        result = train_stop("no-such-job")
        assert result.success is False
        assert result.error_code == ErrorCodes.TRAIN_PROC_NOT_FOUND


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
            checkpoint="/path/to/ckpt.pt",
        )
        assert result.success is True
        assert result.data["job_id"] == "play-123"

    def test_bad_task_name(self, mock_trainer, mock_lock_free):
        from isaac_mcp.tools.lab_train_tools import play_start

        result = play_start(task="bad!!", algo="rsl_rl", checkpoint="/ckpt.pt")
        assert result.success is False
        assert result.error_code == ErrorCodes.INVALID_PARAMETER

    def test_bad_algo(self, mock_trainer, mock_lock_free):
        from isaac_mcp.tools.lab_train_tools import play_start

        result = play_start(task="Isaac-Cartpole-v0", algo="unknown", checkpoint="/ckpt.pt")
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

        with patch("isaac_mcp.tools.lab_train_tools._get_lock", return_value=lock):
            from isaac_mcp.tools.lab_train_tools import play_start

            result = play_start(
                task="Isaac-Cartpole-v0",
                algo="rsl_rl",
                checkpoint="/ckpt.pt",
            )

        assert result.success is False
        assert result.error_code == ErrorCodes.RUNTIME_LOCKED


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
