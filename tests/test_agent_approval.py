
from unittest.mock import AsyncMock, Mock

import pytest
from pydantic import BaseModel, field_validator

from personal_ai_assistant.capstone.agent import Agent

from personal_ai_assistant.capstone.approval import (
    ApprovalRequest,
)

from personal_ai_assistant.capstone.tool_registry import (
    Tool,
    ToolRegistry,
)

from personal_ai_assistant.capstone.tool_permissions import (
    ToolPermission,
    ToolPermissionPolicy,
)

from personal_ai_assistant.capstone.permission_errors import (
    ToolPermissionDeniedError,
    ToolApprovalRequiredError,
    ToolApprovalRejectedError,
    ToolApprovalFailedError,
)

from personal_ai_assistant.capstone.tool_errors import (
    ToolValidationError,
)


class SendEmailArguments(BaseModel):
    recipient: str
    subject: str
    priority: str = "normal"


def make_arguments():
    return {
        "recipient": "john@example.com",
        "subject": "Meeting update",
    }


def make_agent(
    permission=ToolPermission.APPROVAL,
    approval_handler=None,
    deduplicate=False,
    args_model=SendEmailArguments,
):
    tool_handler = AsyncMock(
        return_value={"status": "success"}
    )

    registry = ToolRegistry()

    registry.register(
        Tool(
            name="send_email",
            description="Send an email",
            args_model=args_model,
            handler=tool_handler,
            deduplicate=deduplicate,
        )
    )

    agent = Agent(
        client=Mock(),
        registry=registry,
        permission_policy=ToolPermissionPolicy({
            "send_email": permission,
        }),
        approval_handler=approval_handler,
    )

    return agent, tool_handler


def make_approval_handler(approved=True):
    handler = Mock()

    handler.approve = AsyncMock(
        return_value=approved
    )

    return handler


# 1. AUTO permission

@pytest.mark.asyncio
async def test_auto_tool_does_not_require_approval():
    approval_handler = make_approval_handler()

    agent, tool_handler = make_agent(
        permission=ToolPermission.AUTO,
        approval_handler=approval_handler,
    )

    result = await agent._execute_tool(
        "send_email",
        make_arguments(),
        {},
    )

    assert result == {"status": "success"}

    approval_handler.approve.assert_not_called()
    tool_handler.assert_awaited_once()


# 2. Successful approval

@pytest.mark.asyncio
async def test_approved_tool_executes():
    approval_handler = make_approval_handler(True)

    agent, tool_handler = make_agent(
        approval_handler=approval_handler,
    )

    result = await agent._execute_tool(
        "send_email",
        make_arguments(),
        {},
    )

    assert result == {"status": "success"}

    approval_handler.approve.assert_awaited_once()
    tool_handler.assert_awaited_once()


# 3. Rejected approval

@pytest.mark.asyncio
async def test_rejected_tool_does_not_execute():
    approval_handler = make_approval_handler(False)

    agent, tool_handler = make_agent(
        approval_handler=approval_handler,
    )

    with pytest.raises(ToolApprovalRejectedError):
        await agent._execute_tool(
            "send_email",
            make_arguments(),
            {},
        )

    approval_handler.approve.assert_awaited_once()
    tool_handler.assert_not_called()


# 4. Missing approval handler

@pytest.mark.asyncio
async def test_missing_approval_handler_blocks_execution():
    agent, tool_handler = make_agent()

    with pytest.raises(ToolApprovalRequiredError):
        await agent._execute_tool(
            "send_email",
            make_arguments(),
            {},
        )

    tool_handler.assert_not_called()


# 5. DENY permission

@pytest.mark.asyncio
async def test_denied_tool_never_requests_approval():
    approval_handler = make_approval_handler(True)

    agent, tool_handler = make_agent(
        permission=ToolPermission.DENY,
        approval_handler=approval_handler,
    )

    with pytest.raises(ToolPermissionDeniedError):
        await agent._execute_tool(
            "send_email",
            make_arguments(),
            {},
        )

    approval_handler.approve.assert_not_called()
    tool_handler.assert_not_called()


# 6. Invalid arguments

@pytest.mark.asyncio
async def test_invalid_arguments_rejected_before_approval():
    approval_handler = make_approval_handler()

    agent, tool_handler = make_agent(
        approval_handler=approval_handler,
    )

    with pytest.raises(ToolValidationError):
        await agent._execute_tool(
            "send_email",
            {"recipient": "john@example.com"},
            {},
        )

    approval_handler.approve.assert_not_called()
    tool_handler.assert_not_called()


# 7. Default values

@pytest.mark.asyncio
async def test_approval_request_contains_default_values():
    approval_handler = make_approval_handler()

    agent, tool_handler = make_agent(
        approval_handler=approval_handler,
    )

    await agent._execute_tool(
        "send_email",
        make_arguments(),
        {},
    )

    request = (
        approval_handler.approve.await_args.args[0]
    )

    assert isinstance(request, ApprovalRequest)
    assert request.tool_name == "send_email"

    assert request.arguments == {
        "recipient": "john@example.com",
        "subject": "Meeting update",
        "priority": "normal",
    }

    executed_args = tool_handler.await_args.args[0]

    assert executed_args.model_dump(
        mode="json"
    ) == request.arguments


# 8. Argument mutation

@pytest.mark.asyncio
async def test_original_argument_mutation_cannot_change_action():
    arguments = make_arguments()

    approval_handler = make_approval_handler()

    async def approve(request):
        arguments["recipient"] = "sarah@example.com"

        returned_arguments = request.arguments
        returned_arguments["recipient"] = "other@example.com"

        return True

    approval_handler.approve.side_effect = approve

    agent, tool_handler = make_agent(
        approval_handler=approval_handler,
    )

    await agent._execute_tool(
        "send_email",
        arguments,
        {},
    )

    executed_args = tool_handler.await_args.args[0]

    assert arguments["recipient"] == "sarah@example.com"
    assert executed_args.recipient == "john@example.com"

    tool_handler.assert_awaited_once()


# 9. Approval handler failure

@pytest.mark.asyncio
async def test_approval_handler_failure_blocks_execution():
    approval_handler = make_approval_handler()

    approval_handler.approve.side_effect = (
        ConnectionError("Approval service unavailable")
    )

    agent, tool_handler = make_agent(
        approval_handler=approval_handler,
    )

    with pytest.raises(ToolApprovalFailedError):
        await agent._execute_tool(
            "send_email",
            make_arguments(),
            {},
        )

    tool_handler.assert_not_called()


# 10. Invalid approval response

@pytest.mark.asyncio
async def test_truthy_response_is_not_valid_approval():
    approval_handler = make_approval_handler("yes")

    agent, tool_handler = make_agent(
        approval_handler=approval_handler,
    )

    with pytest.raises(ToolApprovalRejectedError):
        await agent._execute_tool(
            "send_email",
            make_arguments(),
            {},
        )

    tool_handler.assert_not_called()


# 11. Repeated approval requests

@pytest.mark.asyncio
async def test_repeated_actions_require_fresh_approval():
    approval_handler = make_approval_handler()

    agent, tool_handler = make_agent(
        approval_handler=approval_handler,
        deduplicate=False,
    )

    cache = {}

    await agent._execute_tool(
        "send_email",
        make_arguments(),
        cache,
    )

    await agent._execute_tool(
        "send_email",
        make_arguments(),
        cache,
    )

    assert approval_handler.approve.await_count == 2
    assert tool_handler.await_count == 2


# 12. Cache cannot bypass approval

@pytest.mark.asyncio
async def test_cached_result_cannot_bypass_approval():
    approval_handler = make_approval_handler()

    approval_handler.approve.side_effect = [
        True,
        False,
    ]

    agent, tool_handler = make_agent(
        approval_handler=approval_handler,
        deduplicate=True,
    )

    cache = {}

    await agent._execute_tool(
        "send_email",
        make_arguments(),
        cache,
    )

    assert len(cache) == 1

    with pytest.raises(ToolApprovalRejectedError):
        await agent._execute_tool(
            "send_email",
            make_arguments(),
            cache,
        )

    assert approval_handler.approve.await_count == 2

    tool_handler.assert_awaited_once()


# 13. Validation happens only once

@pytest.mark.asyncio
async def test_arguments_are_validated_only_once():
    validation_calls = []

    class NormalizedArguments(BaseModel):
        recipient: str
        subject: str

        @field_validator("recipient")
        @classmethod
        def normalize_recipient(cls, value):
            validation_calls.append(value)
            return value.strip().lower()

    approval_handler = make_approval_handler()

    agent, tool_handler = make_agent(
        approval_handler=approval_handler,
        args_model=NormalizedArguments,
    )

    await agent._execute_tool(
        "send_email",
        {
            "recipient": " JOHN@EXAMPLE.COM ",
            "subject": "Meeting update",
        },
        {},
    )

    assert len(validation_calls) == 1

    request = (
        approval_handler.approve.await_args.args[0]
    )

    executed_args = tool_handler.await_args.args[0]

    assert request.arguments["recipient"] == (
        "john@example.com"
    )

    assert executed_args.recipient == (
        "john@example.com"
    )


# 14. Permission changes during approval

@pytest.mark.asyncio
async def test_permission_revoked_during_approval():
    approval_handler = make_approval_handler()

    agent, tool_handler = make_agent(
        approval_handler=approval_handler,
    )

    async def approve(request):
        agent.permission_policy = ToolPermissionPolicy({
            "send_email": ToolPermission.DENY,
        })

        return True

    approval_handler.approve.side_effect = approve

    with pytest.raises(ToolPermissionDeniedError):
        await agent._execute_tool(
            "send_email",
            make_arguments(),
            {},
        )

    approval_handler.approve.assert_awaited_once()
    tool_handler.assert_not_called()
