"""
Unit tests for bridge/trainer_proc.py

Tests:
- start_train: happy path (mock Popen), script-not-found error
- start_play: happy path (mock Popen), script-not-found error
- status: running/stopped, TB scraper integration
- stop: asserts killpg called, SIGKILL on timeout
- list: returns serialisable dicts
- log path layout
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from isaac_mcp.utils.exceptions import IsaacMCPError
from isaac_mcp.utils.operation_result import ErrorCodes


@pytest.fixture()
def lab_workspace(tmp_path):
    """Create a fake lab_workspace with train.py and play.py for rsl_rl."""
    script_dir = tmp_path / "scripts" / "reinforcement_learning" / "rsl_rl"
    script_dir.mkdir(parents=True)
    (script_dir / "train.py").write_text("# fake train script")
    (script_dir / "play.py").write_text("# fake play script")
    return tmp_path


@pytest.fixture()
def trainer(lab_workspace, tmp_path):
    from isaac_mcp.bridge.trainer_proc import TrainerProc

    log_root = tmp_path / "logs"
    log_root.mkdir()
    return TrainerProc(lab_workspace=lab_workspace, log_root=log_root)


class TestTrainerProcStartTrain:
    def test_start_train_happy_path(self, trainer):
        mock_proc = MagicMock()
        mock_proc.pid = 12345

        with patch("subprocess.Popen", return_value=mock_proc):
            job = trainer.start_train(
                task="Isaac-Cartpole-v0",
                algo="rsl_rl",
                num_envs=4096,
                max_iterations=1500,
                headless=True,
                extra_args=[],
            )

        assert job.pid == 12345
        assert job.job_id in trainer._jobs
        assert "Isaac-Cartpole-v0" in " ".join(job.cmd)
        assert "--task" in job.cmd
        assert "--headless" in job.cmd

    def test_start_train_no_headless_flag_when_false(self, trainer):
        mock_proc = MagicMock()
        mock_proc.pid = 99

        with patch("subprocess.Popen", return_value=mock_proc):
            job = trainer.start_train(
                task="Isaac-Cartpole-v0",
                algo="rsl_rl",
                num_envs=4096,
                max_iterations=1500,
                headless=False,
                extra_args=[],
            )

        assert "--headless" not in job.cmd

    def test_start_train_script_not_found(self, tmp_path):
        from isaac_mcp.bridge.trainer_proc import TrainerProc

        # workspace without scripts
        trainer = TrainerProc(lab_workspace=tmp_path, log_root=tmp_path / "logs")

        with pytest.raises(IsaacMCPError) as exc_info:
            trainer.start_train(
                task="Isaac-Cartpole-v0",
                algo="rsl_rl",
                num_envs=4096,
                max_iterations=1500,
                headless=True,
                extra_args=[],
            )

        assert exc_info.value.error_code == ErrorCodes.TRAIN_PROC_FAILED
        assert "not found" in exc_info.value.message.lower()

    def test_start_train_extra_args_included_in_cmd(self, trainer):
        mock_proc = MagicMock()
        mock_proc.pid = 1

        with patch("subprocess.Popen", return_value=mock_proc):
            job = trainer.start_train(
                task="Isaac-Cartpole-v0",
                algo="rsl_rl",
                num_envs=4096,
                max_iterations=1500,
                headless=True,
                extra_args=["--seed", "42"],
            )

        assert "--seed" in job.cmd
        assert "42" in job.cmd


class TestTrainerProcStartPlay:
    def test_start_play_happy_path(self, trainer):
        mock_proc = MagicMock()
        mock_proc.pid = 5555

        with patch("subprocess.Popen", return_value=mock_proc):
            job = trainer.start_play(
                task="Isaac-Cartpole-v0",
                algo="rsl_rl",
                checkpoint="/path/to/ckpt.pt",
                num_envs=32,
                headless=True,
            )

        assert job.pid == 5555
        assert "--checkpoint" in job.cmd
        assert "/path/to/ckpt.pt" in job.cmd

    def test_start_play_script_not_found(self, tmp_path):
        from isaac_mcp.bridge.trainer_proc import TrainerProc

        trainer = TrainerProc(lab_workspace=tmp_path, log_root=tmp_path / "logs")

        with pytest.raises(IsaacMCPError) as exc_info:
            trainer.start_play(
                task="Isaac-Cartpole-v0",
                algo="rsl_rl",
                checkpoint="/path/ckpt.pt",
                num_envs=32,
                headless=True,
            )

        assert exc_info.value.error_code == ErrorCodes.TRAIN_PROC_FAILED


class TestTrainerProcStatus:
    def test_status_running(self, trainer):
        mock_proc = MagicMock()
        mock_proc.pid = 111
        mock_proc.poll.return_value = None  # still running

        with patch("subprocess.Popen", return_value=mock_proc):
            job = trainer.start_train(
                task="Isaac-Cartpole-v0",
                algo="rsl_rl",
                num_envs=4096,
                max_iterations=1500,
                headless=True,
                extra_args=[],
            )

        status = trainer.status(job.job_id)
        assert status["running"] is True
        assert status["returncode"] is None

    def test_status_stopped(self, trainer):
        mock_proc = MagicMock()
        mock_proc.pid = 222
        mock_proc.poll.return_value = 0  # exited cleanly

        with patch("subprocess.Popen", return_value=mock_proc):
            job = trainer.start_train(
                task="Isaac-Cartpole-v0",
                algo="rsl_rl",
                num_envs=4096,
                max_iterations=1500,
                headless=True,
                extra_args=[],
            )

        status = trainer.status(job.job_id)
        assert status["running"] is False
        assert status["returncode"] == 0

    def test_status_unknown_job_raises(self, trainer):
        with pytest.raises(IsaacMCPError) as exc_info:
            trainer.status("nonexistent-job-id")
        assert exc_info.value.error_code == ErrorCodes.TRAIN_PROC_NOT_FOUND

    def test_status_log_path_set(self, trainer):
        mock_proc = MagicMock()
        mock_proc.pid = 333
        mock_proc.poll.return_value = None

        with patch("subprocess.Popen", return_value=mock_proc):
            job = trainer.start_train(
                task="Isaac-Cartpole-v0",
                algo="rsl_rl",
                num_envs=4096,
                max_iterations=1500,
                headless=True,
                extra_args=[],
            )

        status = trainer.status(job.job_id)
        assert status["log_path"] == str(job.log_dir)

    def test_status_tb_metrics_best_effort_none_when_no_event_file(self, trainer):
        """latest_iteration / latest_reward are None when no TB file present."""
        mock_proc = MagicMock()
        mock_proc.pid = 444
        mock_proc.poll.return_value = None

        with patch("subprocess.Popen", return_value=mock_proc):
            job = trainer.start_train(
                task="Isaac-Cartpole-v0",
                algo="rsl_rl",
                num_envs=4096,
                max_iterations=1500,
                headless=True,
                extra_args=[],
            )

        status = trainer.status(job.job_id)
        assert status["latest_iteration"] is None
        assert status["latest_reward"] is None


class TestTrainerProcStop:
    def test_stop_sends_sigterm(self, trainer):
        mock_proc = MagicMock()
        mock_proc.pid = 999
        mock_proc.poll.return_value = None

        with patch("subprocess.Popen", return_value=mock_proc):
            job = trainer.start_train(
                task="Isaac-Cartpole-v0",
                algo="rsl_rl",
                num_envs=4096,
                max_iterations=1500,
                headless=True,
                extra_args=[],
            )

        with patch("os.getpgid", return_value=1000), patch("os.killpg") as mock_killpg:
            mock_proc.wait.return_value = None  # process exits quickly
            trainer.stop(job.job_id, timeout=5.0)

        # SIGTERM (15) should be sent
        mock_killpg.assert_called_with(1000, 15)

    def test_stop_unknown_job_raises(self, trainer):
        with pytest.raises(IsaacMCPError) as exc_info:
            trainer.stop("no-such-job")
        assert exc_info.value.error_code == ErrorCodes.TRAIN_PROC_NOT_FOUND

    def test_stop_already_finished_is_noop(self, trainer):
        mock_proc = MagicMock()
        mock_proc.pid = 777
        mock_proc.poll.return_value = 0  # already done

        with patch("subprocess.Popen", return_value=mock_proc):
            job = trainer.start_train(
                task="Isaac-Cartpole-v0",
                algo="rsl_rl",
                num_envs=4096,
                max_iterations=1500,
                headless=True,
                extra_args=[],
            )

        # Should not call killpg
        with patch("os.killpg") as mock_killpg:
            trainer.stop(job.job_id)

        mock_killpg.assert_not_called()


class TestTrainerProcList:
    def test_list_empty_initially(self, trainer):
        result = trainer.list()
        assert result == []

    def test_list_returns_all_jobs(self, trainer):
        mock_proc = MagicMock()
        mock_proc.pid = 1
        mock_proc.poll.return_value = None

        with patch("subprocess.Popen", return_value=mock_proc):
            trainer.start_train(
                task="Isaac-Cartpole-v0",
                algo="rsl_rl",
                num_envs=4096,
                max_iterations=1500,
                headless=True,
                extra_args=[],
            )
            trainer.start_train(
                task="Isaac-Cartpole-v0",
                algo="rsl_rl",
                num_envs=4096,
                max_iterations=1500,
                headless=True,
                extra_args=[],
            )

        result = trainer.list()
        assert len(result) == 2
        # All entries are serialisable dicts
        for entry in result:
            assert isinstance(entry, dict)
            assert "job_id" in entry
            assert "running" in entry


class TestLogPathLayout:
    def test_log_dir_per_job(self, trainer):
        mock_proc = MagicMock()
        mock_proc.pid = 1

        with patch("subprocess.Popen", return_value=mock_proc):
            job = trainer.start_train(
                task="Isaac-Cartpole-v0",
                algo="rsl_rl",
                num_envs=4096,
                max_iterations=1500,
                headless=True,
                extra_args=[],
            )

        # log_dir should be under log_root / job_id
        assert job.log_dir.exists()
        assert job.log_dir.name == job.job_id
        assert (job.log_dir / "stdout.log").exists()
        assert (job.log_dir / "stderr.log").exists()
