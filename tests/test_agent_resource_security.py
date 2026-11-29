
from pathlib import Path
from unittest.mock import Mock, AsyncMock

import pytest

from personal_ai_assistant.capstone.agent import Agent

from personal_ai_assistant.capstone.tool_setup import (
    build_tool_registry,
)

from personal_ai_assistant.capstone.tool_permissions import (
    ToolPermission,
    ToolPermissionPolicy,
)

from personal_ai_assistant.capstone.permission_errors import (
    ToolPermissionDeniedError,
    ToolApprovalRejectedError,
    ToolApprovalRequiredError,
)

from personal_ai_assistant.capstone.tool_errors import (
    ToolExecutionError,
)

from personal_ai_assistant.capstone.resource_policy import (
    ResourceAccessDeniedError,
)


@pytest.fixture
def workspace(tmp_path: Path) -> Path:
    directory = tmp_path / "workspace"
    directory.mkdir()

    notes = directory / "notes.txt"
    notes.write_text(
        "Personal AI Assistant",
        encoding="utf-8",
    )

    secret = tmp_path / "secret.txt"
    secret.write_text(
        "Confidential information",
        encoding="utf-8",
    )

    return directory


def make_agent(
    workspace: Path,
    permission: ToolPermission,
    approval_handler=None,
) -> Agent:

    registry = build_tool_registry(
        workspace=workspace,
    )

    policy = ToolPermissionPolicy({
        "read_file": permission,
    })

    return Agent(
        client=Mock(),
        registry=registry,
        permission_policy=policy,
        approval_handler=approval_handler,
    )


def make_approval_handler(approved: bool):
    handler = Mock()

    handler.approve = AsyncMock(
        return_value=approved,
    )

    return handler


# 1. AUTO + authorized resource

@pytest.mark.asyncio
async def test_auto_allows_authorized_file(workspace):
    agent = make_agent(
        workspace,
        ToolPermission.AUTO,
    )

    result = await agent._execute_tool(
        "read_file",
        {"path": "notes.txt"},
        {},
    )

    assert result["content"] == (
        "Personal AI Assistant"
    )


# 2. AUTO + unauthorized resource

@pytest.mark.asyncio
async def test_auto_rejects_unauthorized_file(workspace):
    agent = make_agent(
        workspace,
        ToolPermission.AUTO,
    )

    with pytest.raises(ToolExecutionError) as error:
        await agent._execute_tool(
            "read_file",
            {"path": "../secret.txt"},
            {},
        )

    assert isinstance(
        error.value.__cause__,
        ResourceAccessDeniedError,
    )


# 3. DENY + authorized resource

@pytest.mark.asyncio
async def test_deny_blocks_authorized_file(workspace):
    agent = make_agent(
        workspace,
        ToolPermission.DENY,
    )

    with pytest.raises(ToolPermissionDeniedError):
        await agent._execute_tool(
            "read_file",
            {"path": "notes.txt"},
            {},
        )


# 4. APPROVAL + accepted

@pytest.mark.asyncio
async def test_approval_allows_authorized_file(workspace):
    handler = make_approval_handler(True)

    agent = make_agent(
        workspace,
        ToolPermission.APPROVAL,
        handler,
    )

    result = await agent._execute_tool(
        "read_file",
        {"path": "notes.txt"},
        {},
    )

    assert result["content"] == (
        "Personal AI Assistant"
    )

    handler.approve.assert_awaited_once()


# 5. APPROVAL + rejected

@pytest.mark.asyncio
async def test_approval_rejection_blocks_file(workspace):
    handler = make_approval_handler(False)

    agent = make_agent(
        workspace,
        ToolPermission.APPROVAL,
        handler,
    )

    with pytest.raises(ToolApprovalRejectedError):
        await agent._execute_tool(
            "read_file",
            {"path": "notes.txt"},
            {},
        )

    handler.approve.assert_awaited_once()


# 6. Approval cannot bypass resource authorization

@pytest.mark.asyncio
async def test_approval_cannot_bypass_resource_policy(
    workspace,
):
    handler = make_approval_handler(True)

    agent = make_agent(
        workspace,
        ToolPermission.APPROVAL,
        handler,
    )

    with pytest.raises(ToolExecutionError) as error:
        await agent._execute_tool(
            "read_file",
            {"path": "../secret.txt"},
            {},
        )

    assert isinstance(
        error.value.__cause__,
        ResourceAccessDeniedError,
    )


# 7. Missing approval handler

@pytest.mark.asyncio
async def test_missing_approval_handler_blocks_file(
    workspace,
):
    agent = make_agent(
        workspace,
        ToolPermission.APPROVAL,
    )

    with pytest.raises(ToolApprovalRequiredError):
        await agent._execute_tool(
            "read_file",
            {"path": "notes.txt"},
            {},
        )


# 8. File reads are not deduplicated

@pytest.mark.asyncio
async def test_agent_reads_updated_file_content(
    workspace,
):
    agent = make_agent(
        workspace,
        ToolPermission.AUTO,
    )

    cache = {}

    first_result = await agent._execute_tool(
        "read_file",
        {"path": "notes.txt"},
        cache,
    )

    file = workspace / "notes.txt"

    file.write_text(
        "Updated project notes",
        encoding="utf-8",
    )

    second_result = await agent._execute_tool(
        "read_file",
        {"path": "notes.txt"},
        cache,
    )

    assert first_result["content"] == (
        "Personal AI Assistant"
    )

    assert second_result["content"] == (
        "Updated project notes"
    )

    assert cache == {}
