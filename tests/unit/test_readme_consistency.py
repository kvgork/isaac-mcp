"""
README consistency tests.

Asserts that every registered MCP tool name appears at least once in README.md.
This test fails fast if the tool catalogue drifts — preventing undocumented tools.
"""

import pathlib

import pytest


def get_registered_tools() -> list[str]:
    """Return sorted list of tool names registered in the live server."""
    from isaac_mcp.mcp_protocol.server.server import IsaacMCPServer

    server = IsaacMCPServer()
    tools = server.list_tools()
    return sorted(t["name"] for t in tools)


def get_readme_text() -> str:
    """Return the full text of README.md."""
    readme_path = pathlib.Path(__file__).parent.parent.parent / "README.md"
    assert readme_path.exists(), f"README.md not found at {readme_path}"
    return readme_path.read_text(encoding="utf-8")


class TestReadmeConsistency:
    """Assert every registered tool is documented in README.md."""

    def test_all_tools_present_in_readme(self) -> None:
        """Every tool registered with the server must appear in README.md."""
        tool_names = get_registered_tools()
        readme = get_readme_text()

        missing = [name for name in tool_names if name not in readme]

        assert (
            not missing
        ), f"{len(missing)} tool(s) are registered but missing from README.md:\n" + "\n".join(
            f"  - {name}" for name in missing
        )

    def test_tool_count_is_58(self) -> None:
        """Exactly 58 tools must be registered."""
        tool_names = get_registered_tools()
        assert len(tool_names) == 58, (
            f"Expected 58 tools, got {len(tool_names)}.\n" f"Tools: {tool_names}"
        )

    def test_readme_mentions_isaac_sim_namespace(self) -> None:
        """README must reference the isaac_sim__ namespace."""
        readme = get_readme_text()
        assert "isaac_sim__" in readme, "README.md does not mention 'isaac_sim__' namespace"

    def test_readme_mentions_isaac_lab_namespace(self) -> None:
        """README must reference the isaac_lab__ namespace."""
        readme = get_readme_text()
        assert "isaac_lab__" in readme, "README.md does not mention 'isaac_lab__' namespace"

    def test_readme_mentions_execute_script_security(self) -> None:
        """README security section must mention what is NOT exposed (execute_script)."""
        readme = get_readme_text()
        assert (
            "execute_script" in readme
        ), "README.md must explicitly mention 'execute_script' in the security stance section"

    def test_readme_has_tool_catalogue_section(self) -> None:
        """README must have a tool catalogue section."""
        readme = get_readme_text()
        assert (
            "Tool catalogue" in readme or "tool catalogue" in readme.lower()
        ), "README.md must have a 'Tool catalogue' section"

    def test_readme_has_security_section(self) -> None:
        """README must have a security stance section."""
        readme = get_readme_text()
        assert (
            "Security" in readme or "security" in readme.lower()
        ), "README.md must have a security section"

    def test_readme_has_install_section(self) -> None:
        """README must have an install section."""
        readme = get_readme_text()
        assert (
            "Install" in readme or "install" in readme.lower()
        ), "README.md must have an install section"

    def test_no_tool_appears_twice_in_tool_names(self) -> None:
        """No tool name should be registered twice."""
        tool_names = get_registered_tools()
        seen = set()
        duplicates = []
        for name in tool_names:
            if name in seen:
                duplicates.append(name)
            seen.add(name)
        assert not duplicates, f"Duplicate tool names registered: {duplicates}"

    @pytest.mark.parametrize(
        "tool_name",
        [
            "isaac_sim__start",
            "isaac_sim__shutdown",
            "isaac_sim__status",
            "isaac_lab__train_start",
            "isaac_lab__train_stop",
            "isaac_lab__list_tasks",
            "isaac_sim__generate_3d",
        ],
    )
    def test_key_tools_in_readme(self, tool_name: str) -> None:
        """Specific important tools must appear in README.md."""
        readme = get_readme_text()
        assert tool_name in readme, f"Key tool '{tool_name}' not found in README.md"
