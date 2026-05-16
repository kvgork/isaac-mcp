"""
Unit tests for P3 MCP adapters.

Asserts:
- Correct tool count per adapter (5 + 7 + 6 = 18)
- All 18 frozen tool names are present
- JSON schemas have required[] and no unknown fields
"""

from __future__ import annotations

from isaac_mcp.mcp_protocol.server.adapters.scene_asset_adapter import (
    get_tools as get_scene_asset_tools,
)
from isaac_mcp.mcp_protocol.server.adapters.sensor_adapter import get_tools as get_sensor_tools
from isaac_mcp.mcp_protocol.server.adapters.sim_lifecycle_adapter import (
    get_tools as get_sim_lifecycle_tools,
)

# The frozen tool name set from the plan
FROZEN_TOOL_NAMES = {
    "isaac_sim__start",
    "isaac_sim__shutdown",
    "isaac_sim__step",
    "isaac_sim__reset",
    "isaac_sim__status",
    "isaac_sim__load_usd",
    "isaac_sim__spawn_prim",
    "isaac_sim__despawn_prim",
    "isaac_sim__set_prim_pose",
    "isaac_sim__get_prim_pose",
    "isaac_sim__list_prims",
    "isaac_sim__get_assets_root",
    "isaac_sim__attach_camera",
    "isaac_sim__read_camera",
    "isaac_sim__attach_lidar",
    "isaac_sim__read_lidar",
    "isaac_sim__attach_imu",
    "isaac_sim__read_imu",
}


class TestSimLifecycleAdapter:
    def test_tool_count(self):
        """Sim lifecycle adapter returns exactly 5 tools."""
        tools = get_sim_lifecycle_tools()
        assert len(tools) == 5

    def test_tool_names(self):
        """All 5 lifecycle tool names match frozen set."""
        expected = {
            "isaac_sim__start",
            "isaac_sim__shutdown",
            "isaac_sim__step",
            "isaac_sim__reset",
            "isaac_sim__status",
        }
        names = {t.name for t in get_sim_lifecycle_tools()}
        assert names == expected

    def test_schemas_have_required_and_properties(self):
        """All tools have 'required' and 'properties' in parameters."""
        for tool in get_sim_lifecycle_tools():
            assert "required" in tool.parameters, f"{tool.name} missing 'required'"
            assert "properties" in tool.parameters, f"{tool.name} missing 'properties'"
            assert (
                "additionalProperties" in tool.parameters
            ), f"{tool.name} missing 'additionalProperties'"

    def test_handlers_are_callable(self):
        """All handlers are callable."""
        for tool in get_sim_lifecycle_tools():
            assert callable(tool.handler), f"{tool.name} handler is not callable"

    def test_to_dict_structure(self):
        """to_dict() returns MCP-compliant structure."""
        for tool in get_sim_lifecycle_tools():
            d = tool.to_dict()
            assert "name" in d
            assert "description" in d
            assert "inputSchema" in d
            assert d["inputSchema"]["type"] == "object"


class TestSceneAssetAdapter:
    def test_tool_count(self):
        """Scene asset adapter returns exactly 7 tools."""
        tools = get_scene_asset_tools()
        assert len(tools) == 7

    def test_tool_names(self):
        expected = {
            "isaac_sim__load_usd",
            "isaac_sim__spawn_prim",
            "isaac_sim__despawn_prim",
            "isaac_sim__set_prim_pose",
            "isaac_sim__get_prim_pose",
            "isaac_sim__list_prims",
            "isaac_sim__get_assets_root",
        }
        names = {t.name for t in get_scene_asset_tools()}
        assert names == expected

    def test_required_fields(self):
        """Tools with required args have non-empty required list."""
        required_tools = {
            "isaac_sim__load_usd": {"usd_path", "prim_path"},
            "isaac_sim__spawn_prim": {"prim_type", "prim_path"},
            "isaac_sim__despawn_prim": {"prim_path"},
            "isaac_sim__set_prim_pose": {"prim_path", "position", "orientation"},
            "isaac_sim__get_prim_pose": {"prim_path"},
        }
        tools_by_name = {t.name: t for t in get_scene_asset_tools()}
        for name, expected_req in required_tools.items():
            tool = tools_by_name[name]
            actual_req = set(tool.parameters.get("required", []))
            assert (
                actual_req == expected_req
            ), f"{name}: required={actual_req}, expected={expected_req}"

    def test_schemas_additional_properties_false(self):
        for tool in get_scene_asset_tools():
            assert tool.parameters.get("additionalProperties") is False, f"{tool.name}"

    def test_handlers_callable(self):
        for tool in get_scene_asset_tools():
            assert callable(tool.handler)


class TestSensorAdapter:
    def test_tool_count(self):
        """Sensor adapter returns exactly 6 tools."""
        tools = get_sensor_tools()
        assert len(tools) == 6

    def test_tool_names(self):
        expected = {
            "isaac_sim__attach_camera",
            "isaac_sim__read_camera",
            "isaac_sim__attach_lidar",
            "isaac_sim__read_lidar",
            "isaac_sim__attach_imu",
            "isaac_sim__read_imu",
        }
        names = {t.name for t in get_sensor_tools()}
        assert names == expected

    def test_read_camera_modality_enum(self):
        """read_camera schema has modality enum with rgb/depth/segmentation."""
        tools_by_name = {t.name: t for t in get_sensor_tools()}
        cam_tool = tools_by_name["isaac_sim__read_camera"]
        modality_schema = cam_tool.parameters["properties"]["modality"]
        assert set(modality_schema["enum"]) == {"rgb", "depth", "segmentation"}

    def test_spawn_prim_type_enum(self):
        """spawn_prim schema has prim_type enum."""
        from isaac_mcp.mcp_protocol.server.adapters.scene_asset_adapter import get_tools

        tools_by_name = {t.name: t for t in get_tools()}
        spawn_tool = tools_by_name["isaac_sim__spawn_prim"]
        pt_schema = spawn_tool.parameters["properties"]["prim_type"]
        assert set(pt_schema["enum"]) == {"Cube", "Sphere", "Cylinder", "Xform"}

    def test_handlers_callable(self):
        for tool in get_sensor_tools():
            assert callable(tool.handler)


class TestAllAdaptersCombined:
    def test_total_tool_count_18(self):
        """Total P3 tool count is exactly 18."""
        total = (
            len(get_sim_lifecycle_tools()) + len(get_scene_asset_tools()) + len(get_sensor_tools())
        )
        assert total == 18

    def test_all_frozen_names_present(self):
        """All 18 frozen tool names are present across adapters."""
        all_names = (
            {t.name for t in get_sim_lifecycle_tools()}
            | {t.name for t in get_scene_asset_tools()}
            | {t.name for t in get_sensor_tools()}
        )
        missing = FROZEN_TOOL_NAMES - all_names
        assert not missing, f"Missing frozen tools: {missing}"

    def test_no_extra_names(self):
        """No extra (undocumented) names are registered."""
        all_names = (
            {t.name for t in get_sim_lifecycle_tools()}
            | {t.name for t in get_scene_asset_tools()}
            | {t.name for t in get_sensor_tools()}
        )
        extra = all_names - FROZEN_TOOL_NAMES
        assert not extra, f"Unexpected extra tools: {extra}"

    def test_adapters_init_extends_adapters_list(self):
        """ADAPTERS list in __init__ contains 3 callables after P3."""
        from isaac_mcp.mcp_protocol.server.adapters import ADAPTERS

        assert len(ADAPTERS) >= 3

    def test_server_registers_all_18(self):
        """IsaacMCPServer.list_tools() returns all 18 P3 tools."""
        from isaac_mcp.mcp_protocol.server.server import IsaacMCPServer

        server = IsaacMCPServer()
        tool_names = {t["name"] for t in server.list_tools()}
        missing = FROZEN_TOOL_NAMES - tool_names
        assert not missing, f"Server missing tools: {missing}"
