
import asyncio

from unittest.mock import AsyncMock, Mock

import pytest

from pydantic import BaseModel

from personal_ai_assistant.capstone.agent import Agent

from personal_ai_assistant.capstone.tool_registry import (
    Tool,
    ToolRegistry,
)

from personal_ai_assistant.capstone.tool_permissions import (
    ToolPermission,
    ToolPermissionPolicy,
)

from personal_ai_assistant.capstone.permission_errors import (
    ToolApprovalTimeoutError,
    ToolApprovalFailedError,
)

from personal_ai_assistant.capstone.tool_results import (
    format_tool_error,
)


class EmptyArguments(BaseModel):
    pass


def make_agent(
    approval_handler,
    approval_timeout_seconds: float = 5.0,
):

    tool_handler = AsyncMock(
        return_value={"success": True}
    )

    registry = ToolRegistry()

    registry.register(
        Tool(
            name="sensitive_tool",
            description="Sensitive operation",
            args_model=EmptyArguments,
            handler=tool_handler,
            timeout_seconds=10.0,
        )
    )

    agent = Agent(
        client=Mock(),
        registry=registry,
        permission_policy=ToolPermissionPolicy({
            "sensitive_tool": ToolPermission.APPROVAL,
        }),
        approval_handler=approval_handler,
        approval_timeout_seconds=approval_timeout_seconds,
    )

    return agent, tool_handler


@pytest.mark.asyncio
async def test_approval_before_timeout():

    approval_handler = Mock()

    approval_handler.approve = AsyncMock(
        return_value=True
    )

    agent, tool_handler = make_agent(
        approval_handler
    )

    result = await agent._execute_tool(
        "sensitive_tool",
        {},
        {},
    )

    assert result == {"success": True}

    tool_handler.assert_awaited_once()


@pytest.mark.asyncio
async def test_approval_timeout_blocks_execution():

    never_finished = asyncio.Event()

    async def approve(request):

        await never_finished.wait()

        return True

    approval_handler = Mock()
    approval_handler.approve = approve

    agent, tool_handler = make_agent(
        approval_handler,
        approval_timeout_seconds=0.05,
    )

    with pytest.raises(ToolApprovalTimeoutError):

        await asyncio.wait_for(
            agent._execute_tool(
                "sensitive_tool",
                {},
                {},
            ),
            timeout=5.0,
        )

    tool_handler.assert_not_awaited()


@pytest.mark.asyncio
async def test_late_approval_is_rejected():

    never_finished = asyncio.Event()

    async def approve(request):

        try:
            await never_finished.wait()

        except asyncio.CancelledError:
            return True

        return True

    approval_handler = Mock()
    approval_handler.approve = approve

    agent, tool_handler = make_agent(
        approval_handler,
        approval_timeout_seconds=0.05,
    )

    with pytest.raises(ToolApprovalTimeoutError):

        await asyncio.wait_for(
            agent._execute_tool(
                "sensitive_tool",
                {},
                {},
            ),
            timeout=5.0,
        )

    tool_handler.assert_not_awaited()


@pytest.mark.asyncio
async def test_internal_approval_timeout():

    approval_handler = Mock()

    approval_handler.approve = AsyncMock(
        side_effect=TimeoutError(
            "Internal approval service timeout"
        )
    )

    agent, tool_handler = make_agent(
        approval_handler
    )

    with pytest.raises(ToolApprovalFailedError):

        await agent._execute_tool(
            "sensitive_tool",
            {},
            {},
        )

    tool_handler.assert_not_awaited()


def test_approval_timeout_structured_error():

    error = ToolApprovalTimeoutError(
        "Internal approval details"
    )

    result = format_tool_error(error)

    assert result == {
        "status": "error",
        "error": {
            "code": "TOOL_APPROVAL_TIMEOUT",
            "message": (
                "The approval request expired. "
                "The requested tool was not executed."
            ),
        },
    }


@pytest.mark.parametrize(
    "timeout",
    [
        0,
        -1,
        float("inf"),
        float("-inf"),
        float("nan"),
        True,
        False,
        None,
        "60",
    ],
)
def test_invalid_approval_timeout(timeout):

    with pytest.raises(
        ValueError,
        match="approval_timeout_seconds must be",
    ):

        make_agent(
            approval_handler=Mock(),
            approval_timeout_seconds=timeout,
        )
