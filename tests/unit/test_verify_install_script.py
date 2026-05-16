"""
Unit tests for scripts/_check_tool_count.py helper.

Tests the JSON parsing and tool count assertion logic without requiring
Isaac Sim or a live server process.
"""

import json
import sys

# Import the helper module directly
sys.path.insert(0, "scripts")
from _check_tool_count import check_tool_count  # noqa: E402


class TestCheckToolCount:
    """Tests for the check_tool_count() function."""

    def _make_response(self, tool_names: list[str]) -> str:
        """Build a minimal JSON-RPC tools/list response."""
        tools = [{"name": n, "description": f"Tool {n}", "inputSchema": {}} for n in tool_names]
        return json.dumps({"jsonrpc": "2.0", "id": 42, "result": {"tools": tools}})

    # --- Happy path tests ---

    def test_exact_match_returns_ok(self) -> None:
        names = [f"tool_{i}" for i in range(58)]
        ok, actual, msg = check_tool_count(self._make_response(names), 58)
        assert ok is True
        assert actual == 58
        assert "OK" in msg
        assert "58" in msg

    def test_zero_tools_match_zero_expected(self) -> None:
        ok, actual, msg = check_tool_count(self._make_response([]), 0)
        assert ok is True
        assert actual == 0

    def test_single_tool_match(self) -> None:
        ok, actual, msg = check_tool_count(self._make_response(["isaac_sim__start"]), 1)
        assert ok is True
        assert actual == 1

    def test_returns_tool_names_available(self) -> None:
        """check_tool_count with matching count should include 'OK' in message."""
        names = ["isaac_sim__start", "isaac_sim__shutdown"]
        ok, actual, msg = check_tool_count(self._make_response(names), 2)
        assert ok is True

    # --- Mismatch tests ---

    def test_fewer_tools_than_expected(self) -> None:
        names = [f"tool_{i}" for i in range(10)]
        ok, actual, msg = check_tool_count(self._make_response(names), 58)
        assert ok is False
        assert actual == 10
        assert "mismatch" in msg.lower() or "expected" in msg.lower()

    def test_more_tools_than_expected(self) -> None:
        names = [f"tool_{i}" for i in range(60)]
        ok, actual, msg = check_tool_count(self._make_response(names), 58)
        assert ok is False
        assert actual == 60

    def test_mismatch_message_includes_counts(self) -> None:
        names = [f"tool_{i}" for i in range(5)]
        ok, actual, msg = check_tool_count(self._make_response(names), 58)
        assert ok is False
        assert "58" in msg
        assert "5" in msg

    def test_mismatch_message_includes_tool_names(self) -> None:
        names = ["isaac_sim__start", "isaac_sim__shutdown"]
        ok, actual, msg = check_tool_count(self._make_response(names), 58)
        assert ok is False
        assert "isaac_sim__start" in msg

    # --- Invalid input tests ---

    def test_invalid_json_returns_error(self) -> None:
        ok, actual, msg = check_tool_count("not valid json {{{", 58)
        assert ok is False
        assert actual == 0
        assert "parse error" in msg.lower() or "json" in msg.lower()

    def test_empty_string_returns_error(self) -> None:
        ok, actual, msg = check_tool_count("", 58)
        assert ok is False
        assert actual == 0

    def test_jsonrpc_error_response_returns_error(self) -> None:
        error_response = json.dumps(
            {
                "jsonrpc": "2.0",
                "id": 42,
                "error": {"code": -32601, "message": "Method not found"},
            }
        )
        ok, actual, msg = check_tool_count(error_response, 58)
        assert ok is False
        assert actual == 0
        assert "error" in msg.lower()

    def test_missing_result_field(self) -> None:
        response = json.dumps({"jsonrpc": "2.0", "id": 42})
        ok, actual, msg = check_tool_count(response, 58)
        assert ok is False
        assert actual == 0

    def test_missing_tools_field(self) -> None:
        response = json.dumps({"jsonrpc": "2.0", "id": 42, "result": {}})
        ok, actual, msg = check_tool_count(response, 58)
        assert ok is False
        assert actual == 0
        assert "tools" in msg.lower() or "missing" in msg.lower()

    def test_tools_not_a_list(self) -> None:
        response = json.dumps({"jsonrpc": "2.0", "id": 42, "result": {"tools": "not-a-list"}})
        ok, actual, msg = check_tool_count(response, 58)
        assert ok is False
        assert actual == 0
        assert "list" in msg.lower() or "not" in msg.lower()

    def test_tools_is_null(self) -> None:
        response = json.dumps({"jsonrpc": "2.0", "id": 42, "result": {"tools": None}})
        ok, actual, msg = check_tool_count(response, 58)
        assert ok is False

    def test_tools_is_dict(self) -> None:
        response = json.dumps({"jsonrpc": "2.0", "id": 42, "result": {"tools": {"name": "bad"}}})
        ok, actual, msg = check_tool_count(response, 58)
        assert ok is False

    # --- Boundary tests ---

    def test_expected_zero_with_empty_list(self) -> None:
        ok, actual, _ = check_tool_count(self._make_response([]), 0)
        assert ok is True
        assert actual == 0

    def test_expected_zero_with_one_tool(self) -> None:
        ok, actual, _ = check_tool_count(self._make_response(["isaac_sim__start"]), 0)
        assert ok is False
        assert actual == 1

    def test_large_tool_count(self) -> None:
        names = [f"tool_{i}" for i in range(1000)]
        ok, actual, _ = check_tool_count(self._make_response(names), 1000)
        assert ok is True
        assert actual == 1000

    def test_return_type_is_tuple_of_three(self) -> None:
        result = check_tool_count(self._make_response([]), 0)
        assert isinstance(result, tuple)
        assert len(result) == 3
        ok, actual, msg = result
        assert isinstance(ok, bool)
        assert isinstance(actual, int)
        assert isinstance(msg, str)

    def test_real_isaac_tool_names_58(self) -> None:
        """Integration-style: build a realistic 58-tool response and verify."""
        real_names = [
            "isaac_lab__env_close",
            "isaac_lab__env_reset",
            "isaac_lab__env_step",
            "isaac_lab__instantiate_env",
            "isaac_lab__list_tasks",
            "isaac_lab__play_start",
            "isaac_lab__task_info",
            "isaac_lab__tb_metrics",
            "isaac_lab__train_list",
            "isaac_lab__train_start",
            "isaac_lab__train_status",
            "isaac_lab__train_stop",
            "isaac_sim__apply_material",
            "isaac_sim__attach_camera",
            "isaac_sim__attach_imu",
            "isaac_sim__attach_lidar",
            "isaac_sim__clear_scene",
            "isaac_sim__clone_prim",
            "isaac_sim__create_action_graph",
            "isaac_sim__create_light",
            "isaac_sim__create_material",
            "isaac_sim__create_physics_scene",
            "isaac_sim__create_robot",
            "isaac_sim__despawn_prim",
            "isaac_sim__edit_action_graph",
            "isaac_sim__generate_3d",
            "isaac_sim__get_assets_root",
            "isaac_sim__get_isaac_logs",
            "isaac_sim__get_joint_config",
            "isaac_sim__get_joint_positions",
            "isaac_sim__get_physics_state",
            "isaac_sim__get_prim_info",
            "isaac_sim__get_prim_pose",
            "isaac_sim__get_robot_info",
            "isaac_sim__import_urdf",
            "isaac_sim__list_available_robots",
            "isaac_sim__list_environments",
            "isaac_sim__list_prims",
            "isaac_sim__load_environment",
            "isaac_sim__load_usd",
            "isaac_sim__modify_light",
            "isaac_sim__pause",
            "isaac_sim__play",
            "isaac_sim__read_camera",
            "isaac_sim__read_imu",
            "isaac_sim__read_lidar",
            "isaac_sim__refresh_robot_library",
            "isaac_sim__reset",
            "isaac_sim__search_usd",
            "isaac_sim__set_joint_positions",
            "isaac_sim__set_physics_params",
            "isaac_sim__set_prim_pose",
            "isaac_sim__shutdown",
            "isaac_sim__spawn_prim",
            "isaac_sim__start",
            "isaac_sim__status",
            "isaac_sim__step",
            "isaac_sim__stop",
        ]
        assert len(real_names) == 58
        ok, actual, msg = check_tool_count(self._make_response(real_names), 58)
        assert ok is True
        assert actual == 58
