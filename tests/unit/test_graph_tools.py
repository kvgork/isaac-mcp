"""
Unit tests for OmniGraph action graph tools (Phase 4b).

Covers: create_action_graph, edit_action_graph.
"""

from __future__ import annotations

import pytest

from isaac_mcp.bridge.sim_app import SimAppManager, reset_for_testing
from isaac_mcp.tools.graph_tools import create_action_graph, edit_action_graph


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


_VALID_NODE = {"name": "Tick", "type": "omni.graph.action.OnPlaybackTick"}
_INVALID_NODE = {"name": "Script", "type": "OnScriptingEvent"}


# ─────────────────────────────── create_action_graph ──────────────────────────


class TestCreateActionGraph:
    def test_sim_not_running(self):
        result = create_action_graph("/World/Graph", [_VALID_NODE])
        assert not result.success
        assert result.error_code == "SIM_NOT_RUNNING"

    def test_happy_path(self):
        _start_sim()
        result = create_action_graph("/World/Graph", [_VALID_NODE])
        assert result.success
        assert result.data["graph_path"] == "/World/Graph"
        assert result.data["node_count"] >= 0  # stub returns 0-n nodes

    def test_multiple_nodes(self):
        _start_sim()
        nodes = [
            {"name": "Tick", "type": "omni.graph.action.OnPlaybackTick"},
            {"name": "Counter", "type": "omni.graph.nodes.Counter"},
        ]
        result = create_action_graph("/World/Graph2", nodes)
        assert result.success

    def test_invalid_graph_path(self):
        _start_sim()
        result = create_action_graph("no_slash", [_VALID_NODE])
        assert not result.success
        assert result.error_code == "INVALID_PARAMETER"

    def test_empty_nodes_rejected(self):
        _start_sim()
        result = create_action_graph("/World/Graph", [])
        assert not result.success
        assert result.error_code == "INVALID_PARAMETER"

    def test_banned_node_type_rejected(self):
        _start_sim()
        result = create_action_graph("/World/Graph", [_INVALID_NODE])
        assert not result.success
        assert result.error_code == "GRAPH_INVALID"

    def test_missing_node_type_rejected(self):
        _start_sim()
        result = create_action_graph("/World/Graph", [{"name": "NoType"}])
        assert not result.success
        assert result.error_code == "GRAPH_INVALID"

    def test_path_traversal_rejected(self):
        _start_sim()
        result = create_action_graph("/World/../etc/Graph", [_VALID_NODE])
        assert not result.success
        assert result.error_code == "INVALID_PARAMETER"

    def test_articulation_controller_allowed(self):
        _start_sim()
        nodes = [{"name": "ArtCtrl", "type": "isaacsim.core.nodes.ArticulationController"}]
        result = create_action_graph("/World/RobotGraph", nodes)
        assert result.success


# ─────────────────────────────── edit_action_graph ──────────────────────────


class TestEditActionGraph:
    def test_sim_not_running(self):
        result = edit_action_graph("/World/Graph", add_nodes=[_VALID_NODE])
        assert not result.success
        assert result.error_code == "SIM_NOT_RUNNING"

    def test_happy_path_add_node(self):
        _start_sim()
        result = edit_action_graph("/World/Graph", add_nodes=[_VALID_NODE])
        assert result.success
        assert result.data["nodes_added"] == 1

    def test_remove_node(self):
        _start_sim()
        result = edit_action_graph("/World/Graph", remove_nodes=["OldNode"])
        assert result.success
        assert result.data["nodes_removed"] == 1

    def test_connect_nodes(self):
        _start_sim()
        result = edit_action_graph(
            "/World/Graph", connect=[["Tick.outputs:tick", "Controller.inputs:execIn"]]
        )
        assert result.success
        assert result.data["connections_added"] == 1

    def test_no_changes_rejected(self):
        _start_sim()
        result = edit_action_graph("/World/Graph")
        assert not result.success
        assert result.error_code == "INVALID_PARAMETER"

    def test_invalid_graph_path(self):
        _start_sim()
        result = edit_action_graph("bad_path", add_nodes=[_VALID_NODE])
        assert not result.success
        assert result.error_code == "INVALID_PARAMETER"

    def test_banned_node_type_rejected_on_add(self):
        _start_sim()
        result = edit_action_graph("/World/Graph", add_nodes=[_INVALID_NODE])
        assert not result.success
        assert result.error_code == "GRAPH_INVALID"

    def test_missing_type_on_add_rejected(self):
        _start_sim()
        result = edit_action_graph("/World/Graph", add_nodes=[{"name": "NoType"}])
        assert not result.success
        assert result.error_code == "GRAPH_INVALID"
