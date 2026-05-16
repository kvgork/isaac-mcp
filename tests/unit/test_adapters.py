"""
Unit tests for MCP adapters (P3 + P4 + P4b).

Asserts:
- Correct tool count per adapter
- All 58 frozen tool names are present (18 sim P3 + 28 sim P4b + 12 lab)
- JSON schemas have required[] and no unknown fields
- Total tool count locked at 58
- No banned tools (execute_script, reload_script) present
"""

from __future__ import annotations

from isaac_mcp.mcp_protocol.server.adapters.asset_helpers_adapter import (
    get_tools as get_asset_helpers_tools,
)
from isaac_mcp.mcp_protocol.server.adapters.graph_adapter import get_tools as get_graph_tools
from isaac_mcp.mcp_protocol.server.adapters.lab_env_adapter import (
    get_tools as get_lab_env_tools,
)
from isaac_mcp.mcp_protocol.server.adapters.lab_train_adapter import (
    get_tools as get_lab_train_tools,
)
from isaac_mcp.mcp_protocol.server.adapters.lighting_adapter import get_tools as get_lighting_tools
from isaac_mcp.mcp_protocol.server.adapters.material_adapter import get_tools as get_material_tools
from isaac_mcp.mcp_protocol.server.adapters.robot_adapter import get_tools as get_robot_tools
from isaac_mcp.mcp_protocol.server.adapters.scene_asset_adapter import (
    get_tools as get_scene_asset_tools,
)
from isaac_mcp.mcp_protocol.server.adapters.scene_helpers_adapter import (
    get_tools as get_scene_helpers_tools,
)
from isaac_mcp.mcp_protocol.server.adapters.sensor_adapter import get_tools as get_sensor_tools
from isaac_mcp.mcp_protocol.server.adapters.sim_lifecycle_adapter import (
    get_tools as get_sim_lifecycle_tools,
)
from isaac_mcp.mcp_protocol.server.adapters.sim_state_adapter import (
    get_tools as get_sim_state_tools,
)

# Frozen P3 tool names (18 sim tools)
FROZEN_SIM_P3_TOOL_NAMES = {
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

# New P4b tool names (28 new sim tools)
FROZEN_SIM_P4B_TOOL_NAMES = {
    "isaac_sim__create_physics_scene",
    "isaac_sim__clear_scene",
    "isaac_sim__get_prim_info",
    "isaac_sim__list_environments",
    "isaac_sim__load_environment",
    "isaac_sim__clone_prim",
    "isaac_sim__create_light",
    "isaac_sim__modify_light",
    "isaac_sim__create_robot",
    "isaac_sim__list_available_robots",
    "isaac_sim__refresh_robot_library",
    "isaac_sim__get_robot_info",
    "isaac_sim__set_joint_positions",
    "isaac_sim__get_joint_positions",
    "isaac_sim__create_material",
    "isaac_sim__apply_material",
    "isaac_sim__import_urdf",
    "isaac_sim__search_usd",
    "isaac_sim__generate_3d",
    "isaac_sim__create_action_graph",
    "isaac_sim__edit_action_graph",
    "isaac_sim__play",
    "isaac_sim__pause",
    "isaac_sim__stop",
    "isaac_sim__set_physics_params",
    "isaac_sim__get_isaac_logs",
    "isaac_sim__get_physics_state",
    "isaac_sim__get_joint_config",
}

FROZEN_LAB_TOOL_NAMES = {
    "isaac_lab__list_tasks",
    "isaac_lab__task_info",
    "isaac_lab__instantiate_env",
    "isaac_lab__env_step",
    "isaac_lab__env_reset",
    "isaac_lab__env_close",
    "isaac_lab__train_start",
    "isaac_lab__train_status",
    "isaac_lab__train_stop",
    "isaac_lab__train_list",
    "isaac_lab__play_start",
    "isaac_lab__tb_metrics",
}

FROZEN_TOOL_NAMES = FROZEN_SIM_P3_TOOL_NAMES | FROZEN_SIM_P4B_TOOL_NAMES | FROZEN_LAB_TOOL_NAMES

# Banned tool names (security constraint C3)
BANNED_TOOL_NAMES = {
    "execute_script",
    "reload_script",
    "isaac_sim__execute_script",
    "isaac_sim__reload_script",
}


def _all_p4b_tools():
    return (
        list(get_scene_helpers_tools())
        + list(get_lighting_tools())
        + list(get_robot_tools())
        + list(get_material_tools())
        + list(get_asset_helpers_tools())
        + list(get_graph_tools())
        + list(get_sim_state_tools())
    )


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


class TestLabEnvAdapter:
    def test_tool_count(self):
        """Lab env adapter returns exactly 6 tools."""
        tools = get_lab_env_tools()
        assert len(tools) == 6

    def test_tool_names(self):
        expected = {
            "isaac_lab__list_tasks",
            "isaac_lab__task_info",
            "isaac_lab__instantiate_env",
            "isaac_lab__env_step",
            "isaac_lab__env_reset",
            "isaac_lab__env_close",
        }
        names = {t.name for t in get_lab_env_tools()}
        assert names == expected

    def test_task_arg_required_where_expected(self):
        """task_info and instantiate_env require 'task'; others do not."""
        tools_by_name = {t.name: t for t in get_lab_env_tools()}

        assert "task" in tools_by_name["isaac_lab__task_info"].parameters["required"]
        assert "task" in tools_by_name["isaac_lab__instantiate_env"].parameters["required"]

        # list_tasks, env_step, env_reset, env_close have no required task
        assert "task" not in tools_by_name["isaac_lab__list_tasks"].parameters["required"]

    def test_env_step_requires_actions(self):
        tools_by_name = {t.name: t for t in get_lab_env_tools()}
        assert "actions" in tools_by_name["isaac_lab__env_step"].parameters["required"]

    def test_handlers_callable(self):
        for tool in get_lab_env_tools():
            assert callable(tool.handler)

    def test_schemas_additional_properties_false(self):
        for tool in get_lab_env_tools():
            assert tool.parameters.get("additionalProperties") is False, f"{tool.name}"


class TestLabTrainAdapter:
    def test_tool_count(self):
        """Lab train adapter returns exactly 6 tools."""
        tools = get_lab_train_tools()
        assert len(tools) == 6

    def test_tool_names(self):
        expected = {
            "isaac_lab__train_start",
            "isaac_lab__train_status",
            "isaac_lab__train_stop",
            "isaac_lab__train_list",
            "isaac_lab__play_start",
            "isaac_lab__tb_metrics",
        }
        names = {t.name for t in get_lab_train_tools()}
        assert names == expected

    def test_train_start_required_fields(self):
        tools_by_name = {t.name: t for t in get_lab_train_tools()}
        train_tool = tools_by_name["isaac_lab__train_start"]
        required = set(train_tool.parameters["required"])
        assert "task" in required
        assert "algo" in required

    def test_train_start_algo_enum(self):
        tools_by_name = {t.name: t for t in get_lab_train_tools()}
        train_tool = tools_by_name["isaac_lab__train_start"]
        algo_schema = train_tool.parameters["properties"]["algo"]
        assert set(algo_schema["enum"]) == {"rsl_rl", "rl_games", "sb3", "skrl"}

    def test_play_start_required_fields(self):
        tools_by_name = {t.name: t for t in get_lab_train_tools()}
        play_tool = tools_by_name["isaac_lab__play_start"]
        required = set(play_tool.parameters["required"])
        assert "task" in required
        assert "algo" in required
        assert "checkpoint" in required

    def test_handlers_callable(self):
        for tool in get_lab_train_tools():
            assert callable(tool.handler)

    def test_schemas_additional_properties_false(self):
        for tool in get_lab_train_tools():
            assert tool.parameters.get("additionalProperties") is False, f"{tool.name}"


class TestSceneHelpersAdapter:
    def test_tool_count(self):
        """Scene helpers adapter returns exactly 5 tools."""
        tools = get_scene_helpers_tools()
        assert len(tools) == 5

    def test_tool_names(self):
        expected = {
            "isaac_sim__create_physics_scene",
            "isaac_sim__clear_scene",
            "isaac_sim__get_prim_info",
            "isaac_sim__list_environments",
            "isaac_sim__load_environment",
        }
        names = {t.name for t in get_scene_helpers_tools()}
        assert names == expected

    def test_get_prim_info_requires_prim_path(self):
        tools_by_name = {t.name: t for t in get_scene_helpers_tools()}
        tool = tools_by_name["isaac_sim__get_prim_info"]
        assert "prim_path" in tool.parameters["required"]

    def test_load_environment_requires_name(self):
        tools_by_name = {t.name: t for t in get_scene_helpers_tools()}
        tool = tools_by_name["isaac_sim__load_environment"]
        assert "name" in tool.parameters["required"]

    def test_handlers_callable(self):
        for tool in get_scene_helpers_tools():
            assert callable(tool.handler)

    def test_schemas_additional_properties_false(self):
        for tool in get_scene_helpers_tools():
            assert tool.parameters.get("additionalProperties") is False, f"{tool.name}"


class TestLightingAdapter:
    def test_tool_count(self):
        """Lighting adapter returns exactly 2 tools."""
        tools = get_lighting_tools()
        assert len(tools) == 2

    def test_tool_names(self):
        expected = {"isaac_sim__create_light", "isaac_sim__modify_light"}
        names = {t.name for t in get_lighting_tools()}
        assert names == expected

    def test_create_light_requires_prim_path(self):
        tools_by_name = {t.name: t for t in get_lighting_tools()}
        tool = tools_by_name["isaac_sim__create_light"]
        assert "prim_path" in tool.parameters["required"]

    def test_create_light_type_enum(self):
        tools_by_name = {t.name: t for t in get_lighting_tools()}
        tool = tools_by_name["isaac_sim__create_light"]
        enum_vals = set(tool.parameters["properties"]["light_type"]["enum"])
        assert enum_vals == {"Distant", "Sphere", "Disk", "Rect", "Cylinder", "Dome"}

    def test_handlers_callable(self):
        for tool in get_lighting_tools():
            assert callable(tool.handler)


class TestRobotAdapter:
    def test_tool_count(self):
        """Robot adapter returns exactly 7 tools."""
        tools = get_robot_tools()
        assert len(tools) == 7

    def test_tool_names(self):
        expected = {
            "isaac_sim__clone_prim",
            "isaac_sim__create_robot",
            "isaac_sim__list_available_robots",
            "isaac_sim__refresh_robot_library",
            "isaac_sim__get_robot_info",
            "isaac_sim__set_joint_positions",
            "isaac_sim__get_joint_positions",
        }
        names = {t.name for t in get_robot_tools()}
        assert names == expected

    def test_create_robot_requires_type_and_path(self):
        tools_by_name = {t.name: t for t in get_robot_tools()}
        tool = tools_by_name["isaac_sim__create_robot"]
        required = set(tool.parameters["required"])
        assert "robot_type" in required
        assert "prim_path" in required

    def test_set_joint_positions_requires_positions(self):
        tools_by_name = {t.name: t for t in get_robot_tools()}
        tool = tools_by_name["isaac_sim__set_joint_positions"]
        required = set(tool.parameters["required"])
        assert "prim_path" in required
        assert "positions" in required

    def test_handlers_callable(self):
        for tool in get_robot_tools():
            assert callable(tool.handler)


class TestMaterialAdapter:
    def test_tool_count(self):
        """Material adapter returns exactly 2 tools."""
        tools = get_material_tools()
        assert len(tools) == 2

    def test_tool_names(self):
        expected = {"isaac_sim__create_material", "isaac_sim__apply_material"}
        names = {t.name for t in get_material_tools()}
        assert names == expected

    def test_apply_material_requires_both_paths(self):
        tools_by_name = {t.name: t for t in get_material_tools()}
        tool = tools_by_name["isaac_sim__apply_material"]
        required = set(tool.parameters["required"])
        assert "prim_path" in required
        assert "material_prim_path" in required

    def test_handlers_callable(self):
        for tool in get_material_tools():
            assert callable(tool.handler)


class TestAssetHelpersAdapter:
    def test_tool_count(self):
        """Asset helpers adapter returns exactly 3 tools."""
        tools = get_asset_helpers_tools()
        assert len(tools) == 3

    def test_tool_names(self):
        expected = {
            "isaac_sim__import_urdf",
            "isaac_sim__search_usd",
            "isaac_sim__generate_3d",
        }
        names = {t.name for t in get_asset_helpers_tools()}
        assert names == expected

    def test_import_urdf_requires_paths(self):
        tools_by_name = {t.name: t for t in get_asset_helpers_tools()}
        tool = tools_by_name["isaac_sim__import_urdf"]
        required = set(tool.parameters["required"])
        assert "urdf_path" in required
        assert "dest_prim_path" in required

    def test_search_usd_requires_query(self):
        tools_by_name = {t.name: t for t in get_asset_helpers_tools()}
        tool = tools_by_name["isaac_sim__search_usd"]
        assert "query" in tool.parameters["required"]

    def test_handlers_callable(self):
        for tool in get_asset_helpers_tools():
            assert callable(tool.handler)


class TestGraphAdapter:
    def test_tool_count(self):
        """Graph adapter returns exactly 2 tools."""
        tools = get_graph_tools()
        assert len(tools) == 2

    def test_tool_names(self):
        expected = {"isaac_sim__create_action_graph", "isaac_sim__edit_action_graph"}
        names = {t.name for t in get_graph_tools()}
        assert names == expected

    def test_create_graph_requires_path_and_nodes(self):
        tools_by_name = {t.name: t for t in get_graph_tools()}
        tool = tools_by_name["isaac_sim__create_action_graph"]
        required = set(tool.parameters["required"])
        assert "graph_path" in required
        assert "nodes" in required

    def test_handlers_callable(self):
        for tool in get_graph_tools():
            assert callable(tool.handler)


class TestSimStateAdapter:
    def test_tool_count(self):
        """Sim state adapter returns exactly 7 tools."""
        tools = get_sim_state_tools()
        assert len(tools) == 7

    def test_tool_names(self):
        expected = {
            "isaac_sim__play",
            "isaac_sim__pause",
            "isaac_sim__stop",
            "isaac_sim__set_physics_params",
            "isaac_sim__get_isaac_logs",
            "isaac_sim__get_physics_state",
            "isaac_sim__get_joint_config",
        }
        names = {t.name for t in get_sim_state_tools()}
        assert names == expected

    def test_get_joint_config_requires_prim_path(self):
        tools_by_name = {t.name: t for t in get_sim_state_tools()}
        tool = tools_by_name["isaac_sim__get_joint_config"]
        assert "prim_path" in tool.parameters["required"]

    def test_get_isaac_logs_has_level_enum(self):
        tools_by_name = {t.name: t for t in get_sim_state_tools()}
        tool = tools_by_name["isaac_sim__get_isaac_logs"]
        enum_vals = set(tool.parameters["properties"]["level"]["enum"])
        assert enum_vals == {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}

    def test_handlers_callable(self):
        for tool in get_sim_state_tools():
            assert callable(tool.handler)


class TestAllAdaptersCombined:
    def _get_all_names(self):
        return (
            {t.name for t in get_sim_lifecycle_tools()}
            | {t.name for t in get_scene_asset_tools()}
            | {t.name for t in get_sensor_tools()}
            | {t.name for t in get_lab_env_tools()}
            | {t.name for t in get_lab_train_tools()}
            | {t.name for t in get_scene_helpers_tools()}
            | {t.name for t in get_lighting_tools()}
            | {t.name for t in get_robot_tools()}
            | {t.name for t in get_material_tools()}
            | {t.name for t in get_asset_helpers_tools()}
            | {t.name for t in get_graph_tools()}
            | {t.name for t in get_sim_state_tools()}
        )

    def test_total_tool_count_locked(self):
        """LOCKED: Total tool count must be exactly 58 (18 P3 sim + 28 P4b sim + 12 lab)."""
        total = (
            len(get_sim_lifecycle_tools())  # 5
            + len(get_scene_asset_tools())  # 7
            + len(get_sensor_tools())  # 6
            + len(get_lab_env_tools())  # 6
            + len(get_lab_train_tools())  # 6
            + len(get_scene_helpers_tools())  # 5
            + len(get_lighting_tools())  # 2
            + len(get_robot_tools())  # 7
            + len(get_material_tools())  # 2
            + len(get_asset_helpers_tools())  # 3
            + len(get_graph_tools())  # 2
            + len(get_sim_state_tools())  # 7
        )
        assert total == 58, f"Expected 58 tools total, got {total}"

    def test_all_frozen_names_present(self):
        """All 58 frozen tool names are present across adapters."""
        all_names = self._get_all_names()
        missing = FROZEN_TOOL_NAMES - all_names
        assert not missing, f"Missing frozen tools: {missing}"

    def test_no_banned_tools(self):
        """No banned tool names (execute_script, reload_script) present."""
        all_names = self._get_all_names()
        banned_present = BANNED_TOOL_NAMES & all_names
        assert not banned_present, f"Banned tools present: {banned_present}"

    def test_adapters_init_extends_adapters_list(self):
        """ADAPTERS list in __init__ contains 12 callables after P3+P4+P4b."""
        from isaac_mcp.mcp_protocol.server.adapters import ADAPTERS

        assert len(ADAPTERS) == 12

    def test_server_registers_all_58(self):
        """IsaacMCPServer.list_tools() returns all 58 tools."""
        from isaac_mcp.mcp_protocol.server.server import IsaacMCPServer

        server = IsaacMCPServer()
        tool_names = {t["name"] for t in server.list_tools()}
        missing = FROZEN_TOOL_NAMES - tool_names
        assert not missing, f"Server missing tools: {missing}"
        assert len(tool_names) == 58, f"Expected 58, got {len(tool_names)}"

    def test_p4b_new_tools_present(self):
        """All 28 P4b new tool names are present."""
        all_names = self._get_all_names()
        missing = FROZEN_SIM_P4B_TOOL_NAMES - all_names
        assert not missing, f"Missing P4b tools: {missing}"

    def test_p3_tools_still_present(self):
        """P3 tools are not removed by P4b."""
        all_names = self._get_all_names()
        missing = FROZEN_SIM_P3_TOOL_NAMES - all_names
        assert not missing, f"P3 tools removed: {missing}"
