"""
Unit tests for asset helper tools (Phase 4b).

Covers: import_urdf, search_usd, generate_3d.
"""

from __future__ import annotations

import os
import tempfile

import pytest

from isaac_mcp.bridge.sim_app import SimAppManager, reset_for_testing
from isaac_mcp.tools.asset_helpers import generate_3d, import_urdf, search_usd


@pytest.fixture(autouse=True)
def _reset_sim():
    reset_for_testing()
    yield
    reset_for_testing()


def _start_sim():
    sim = SimAppManager()
    sim._app = object()
    sim._headless = True
    sim._physics_dt = 1 / 60
    sim._rendering_dt = 1 / 60
    sim._terminal = False


# ─────────────────────────────── import_urdf ──────────────────────────────


class TestImportUrdf:
    def test_sim_not_running(self):
        result = import_urdf("/tmp/test.urdf", "/World/Robot")
        assert not result.success
        assert result.error_code == "SIM_NOT_RUNNING"

    def test_file_not_found(self):
        _start_sim()
        result = import_urdf("/tmp/does_not_exist.urdf", "/World/Robot")
        assert not result.success
        assert result.error_code == "URDF_IMPORT_FAILED"

    def test_path_traversal_rejected(self):
        _start_sim()
        result = import_urdf("/tmp/../etc/passwd", "/World/Robot")
        assert not result.success
        assert result.error_code == "INVALID_PARAMETER"

    def test_relative_path_rejected(self):
        _start_sim()
        result = import_urdf("relative/path/robot.urdf", "/World/Robot")
        assert not result.success
        assert result.error_code == "INVALID_PARAMETER"

    def test_invalid_dest_path(self):
        _start_sim()
        with tempfile.NamedTemporaryFile(suffix=".urdf", dir="/tmp", delete=False) as f:
            f.write(b"<robot/>")
            tmp_path = f.name
        try:
            result = import_urdf(tmp_path, "no_slash")
            assert not result.success
            assert result.error_code == "INVALID_PARAMETER"
        finally:
            os.unlink(tmp_path)

    def test_happy_path(self):
        _start_sim()
        with tempfile.NamedTemporaryFile(suffix=".urdf", dir="/tmp", delete=False) as f:
            f.write(b"<robot/>")
            tmp_path = f.name
        try:
            result = import_urdf(tmp_path, "/World/ImportedRobot")
            assert result.success
            assert result.data["urdf_path"] == tmp_path
            assert result.data["dest_prim_path"] == "/World/ImportedRobot"
        finally:
            os.unlink(tmp_path)

    def test_path_outside_allowed_dirs_rejected(self):
        _start_sim()
        result = import_urdf("/var/log/test.urdf", "/World/Robot")
        assert not result.success
        assert result.error_code == "INVALID_PARAMETER"


# ─────────────────────────────── search_usd ──────────────────────────────


class TestSearchUsd:
    def test_sim_not_running(self):
        result = search_usd("robot")
        assert not result.success
        assert result.error_code == "SIM_NOT_RUNNING"

    def test_empty_query_rejected(self):
        _start_sim()
        result = search_usd("")
        assert not result.success
        assert result.error_code == "INVALID_PARAMETER"

    def test_nonexistent_asset_root(self):
        _start_sim()
        result = search_usd("robot", asset_root="/tmp/definitely_does_not_exist_xyzxyz")
        assert not result.success
        assert result.error_code == "INVALID_PARAMETER"

    def test_search_in_tmp(self):
        _start_sim()
        # Create a temp USD file and search for it
        with tempfile.NamedTemporaryFile(
            suffix=".usd", dir="/tmp", prefix="test_robot_", delete=False
        ) as f:
            f.write(b"#usda 1.0\n")
            tmp_path = f.name
            tmp_name = os.path.basename(tmp_path)
        try:
            result = search_usd("test_robot_", asset_root="/tmp")
            assert result.success
            assert result.data["count"] >= 1
            found_names = [r["name"] for r in result.data["results"]]
            assert tmp_name in found_names
        finally:
            os.unlink(tmp_path)

    def test_max_results_capped(self):
        _start_sim()
        result = search_usd("robot", asset_root="/tmp", max_results=5)
        assert result.success
        assert result.data["count"] <= 5

    def test_no_results_is_success(self):
        _start_sim()
        result = search_usd("xyzzy_not_a_real_robot_name_123", asset_root="/tmp")
        assert result.success
        assert result.data["count"] == 0

    def test_invalid_asset_root_traversal(self):
        _start_sim()
        result = search_usd("robot", asset_root="/tmp/../etc")
        assert not result.success
        assert result.error_code == "INVALID_PARAMETER"


# ─────────────────────────────── generate_3d ──────────────────────────────


class TestGenerate3d:
    def test_sim_not_running(self):
        result = generate_3d(text_prompt="a robot arm")
        assert not result.success
        assert result.error_code == "SIM_NOT_RUNNING"

    def test_no_endpoint_configured_returns_error(self, monkeypatch):
        _start_sim()
        monkeypatch.delenv("ISAAC_MCP_GEN3D_ENDPOINT", raising=False)
        result = generate_3d(text_prompt="a robot arm")
        assert not result.success
        assert result.error_code == "INVALID_PARAMETER"
        assert "ISAAC_MCP_GEN3D_ENDPOINT" in result.error

    def test_no_prompt_or_url_returns_error(self, monkeypatch):
        _start_sim()
        monkeypatch.setenv("ISAAC_MCP_GEN3D_ENDPOINT", "http://localhost:8080/gen")
        result = generate_3d()
        assert not result.success
        assert result.error_code == "INVALID_PARAMETER"

    def test_invalid_dest_prim_path(self, monkeypatch):
        _start_sim()
        monkeypatch.setenv("ISAAC_MCP_GEN3D_ENDPOINT", "http://localhost:8080/gen")
        result = generate_3d(text_prompt="robot", dest_prim_path="bad_path")
        assert not result.success
        assert result.error_code == "INVALID_PARAMETER"

    def test_endpoint_set_but_fails(self, monkeypatch):
        """Even with endpoint set, connection failure returns error gracefully."""
        _start_sim()
        monkeypatch.setenv("ISAAC_MCP_GEN3D_ENDPOINT", "http://localhost:99999/gen")
        result = generate_3d(text_prompt="a robot arm")
        # Should fail with connection error, not crash
        assert not result.success
        # Error code may be UNKNOWN_ERROR due to connection failure

    def test_search_usd_omniverse_root_rejected(self, monkeypatch):
        """M1 fix: omniverse:// asset_root should be rejected with INVALID_PARAMETER."""
        _start_sim()
        result = search_usd("robot", asset_root="omniverse://localhost/NVIDIA/Assets")
        assert not result.success
        assert result.error_code == "INVALID_PARAMETER"
        assert "omniverse://" in result.error

    def test_generate_3d_tmp_cleanup_on_error(self, monkeypatch, tmp_path):
        """M2 fix: temp file is removed when an error occurs after file creation."""
        from unittest.mock import MagicMock, patch

        _start_sim()
        monkeypatch.setenv("ISAAC_MCP_GEN3D_ENDPOINT", "http://localhost:8080/gen")

        # Simulate a successful HTTP response but a failure in add_reference_to_stage
        fake_resp = MagicMock()
        fake_resp.__enter__ = lambda s: s
        fake_resp.__exit__ = MagicMock(return_value=False)
        fake_resp.status = 200
        fake_resp.read.return_value = b"fake usd content"

        created_tmp_paths: list[str] = []
        original_ntf = __import__("tempfile").NamedTemporaryFile

        class TrackingNTF:
            def __init__(self, *a, **kw):
                self._ntf = original_ntf(*a, **kw)
                created_tmp_paths.append(self._ntf.name)

            def __enter__(self):
                return self._ntf.__enter__()

            def __exit__(self, *args):
                return self._ntf.__exit__(*args)

        with (
            patch("urllib.request.urlopen", return_value=fake_resp),
            patch("tempfile.NamedTemporaryFile", TrackingNTF),
            patch(
                "isaacsim.core.utils.stage.add_reference_to_stage",
                side_effect=RuntimeError("stage error"),
            ),
        ):
            result = generate_3d(text_prompt="a robot arm")

        assert not result.success
        # Verify the tmp file was cleaned up
        for p in created_tmp_paths:
            assert not os.path.exists(p), f"Tmp file was not cleaned up: {p}"
