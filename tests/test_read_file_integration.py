
from pathlib import Path

import pytest

from personal_ai_assistant.capstone.tool_setup import (
    build_tool_registry,
)
from personal_ai_assistant.capstone.security_setup import (
    build_permission_policy,
)
from personal_ai_assistant.capstone.tool_permissions import (
    ToolPermission,
)
from personal_ai_assistant.capstone.tool_errors import (
    ToolExecutionError,
    ToolValidationError,
)
from personal_ai_assistant.capstone.resource_policy import (
    ResourceAccessDeniedError,
)


@pytest.fixture
def workspace(tmp_path: Path) -> Path:
    directory = tmp_path / "workspace"
    directory.mkdir()

    file = directory / "notes.txt"
    file.write_text(
        "Personal AI Assistant",
        encoding="utf-8",
    )

    return directory


# 1. Registry without workspace

def test_registry_without_workspace():
    registry = build_tool_registry()

    assert registry.get("read_file") is None


# 2. Registry with workspace

def test_registry_with_workspace(workspace):
    registry = build_tool_registry(
        workspace=workspace
    )

    assert registry.get("read_file") is not None


# 3. Existing tools remain registered

def test_existing_tools_remain_registered(workspace):
    registry = build_tool_registry(
        workspace=workspace
    )

    assert registry.get("get_current_time") is not None
    assert registry.get("create_reminder") is not None


# 4. Tool configuration

def test_read_file_tool_configuration(workspace):
    registry = build_tool_registry(
        workspace=workspace
    )

    tool = registry.get("read_file")

    assert tool is not None
    assert tool.parallel_safe is True
    assert tool.deduplicate is False


# 5. Tool definition

def test_read_file_tool_definition(workspace):
    registry = build_tool_registry(
        workspace=workspace
    )

    definitions = registry.get_definitions()

    definition = next(
        item
        for item in definitions
        if item["name"] == "read_file"
    )

    schema = definition["input_schema"]

    assert schema["type"] == "object"
    assert schema["properties"]["path"]["type"] == "string"
    assert "path" in schema["required"]
    assert schema["additionalProperties"] is False


# 6. Valid file execution

@pytest.mark.asyncio
async def test_execute_read_file(workspace):
    registry = build_tool_registry(
        workspace=workspace
    )

    result = await registry.execute(
        "read_file",
        {"path": "notes.txt"},
    )

    assert result == {
        "path": "notes.txt",
        "content": "Personal AI Assistant",
        "size_bytes": 21,
    }


# 7. Unauthorized file execution

@pytest.mark.asyncio
async def test_reject_unauthorized_file(
    workspace,
    tmp_path,
):
    secret = tmp_path / "secret.txt"

    secret.write_text(
        "Confidential information",
        encoding="utf-8",
    )

    registry = build_tool_registry(
        workspace=workspace
    )

    with pytest.raises(ToolExecutionError) as error:
        await registry.execute(
            "read_file",
            {"path": "../secret.txt"},
        )

    assert isinstance(
        error.value.__cause__,
        ResourceAccessDeniedError,
    )


# 8. Invalid arguments

@pytest.mark.asyncio
async def test_reject_invalid_arguments(workspace):
    registry = build_tool_registry(
        workspace=workspace
    )

    with pytest.raises(ToolValidationError):
        await registry.execute(
            "read_file",
            {"path": ""},
        )


# 9. Invalid workspace

def test_reject_invalid_workspace(tmp_path):
    nonexistent = tmp_path / "nonexistent"

    with pytest.raises(FileNotFoundError):
        build_tool_registry(
            workspace=nonexistent
        )


# 10. Updated file content

@pytest.mark.asyncio
async def test_read_updated_file_content(workspace):
    registry = build_tool_registry(
        workspace=workspace
    )

    first_result = await registry.execute(
        "read_file",
        {"path": "notes.txt"},
    )

    file = workspace / "notes.txt"

    file.write_text(
        "Updated project notes",
        encoding="utf-8",
    )

    second_result = await registry.execute(
        "read_file",
        {"path": "notes.txt"},
    )

    assert first_result["content"] == (
        "Personal AI Assistant"
    )

    assert second_result["content"] == (
        "Updated project notes"
    )


# 11. Permission configuration

def test_read_file_permission():
    policy = build_permission_policy()

    assert policy.get_permission("read_file") == (
        ToolPermission.AUTO
    )
