
from unittest.mock import AsyncMock

import pytest
from pydantic import BaseModel

from personal_ai_assistant.capstone.tool_registry import (
    Tool,
    ToolRegistry,
)

from personal_ai_assistant.capstone.tool_errors import (
    ToolNotFoundError,
    ToolValidationError,
)


class SendEmailArguments(BaseModel):
    recipient: str
    subject: str
    priority: str = "normal"


class OtherArguments(BaseModel):
    message: str


@pytest.fixture
def email_registry():
    handler = AsyncMock(
        return_value={"status": "success"}
    )

    registry = ToolRegistry()

    registry.register(
        Tool(
            name="send_email",
            description="Send an email",
            args_model=SendEmailArguments,
            handler=handler,
        )
    )

    return registry, handler


def test_validate_arguments_returns_correct_model(
    email_registry,
):
    registry, _ = email_registry

    result = registry.validate_arguments(
        "send_email",
        {
            "recipient": "john@example.com",
            "subject": "Meeting update",
        },
    )

    assert isinstance(result, SendEmailArguments)
    assert result.recipient == "john@example.com"
    assert result.subject == "Meeting update"


def test_validate_arguments_includes_defaults(
    email_registry,
):
    registry, _ = email_registry

    result = registry.validate_arguments(
        "send_email",
        {
            "recipient": "john@example.com",
            "subject": "Meeting update",
        },
    )

    assert result.priority == "normal"


def test_validate_arguments_rejects_invalid_input(
    email_registry,
):
    registry, handler = email_registry

    with pytest.raises(ToolValidationError):
        registry.validate_arguments(
            "send_email",
            {
                "recipient": "john@example.com",
            },
        )

    handler.assert_not_called()


def test_validate_arguments_rejects_unknown_tool(
    email_registry,
):
    registry, _ = email_registry

    with pytest.raises(ToolNotFoundError):
        registry.validate_arguments(
            "unknown_tool",
            {},
        )


def test_validate_arguments_does_not_execute_tool(
    email_registry,
):
    registry, handler = email_registry

    registry.validate_arguments(
        "send_email",
        {
            "recipient": "john@example.com",
            "subject": "Meeting update",
        },
    )

    handler.assert_not_called()


@pytest.mark.asyncio
async def test_execute_validated_executes_handler(
    email_registry,
):
    registry, handler = email_registry

    validated_args = registry.validate_arguments(
        "send_email",
        {
            "recipient": "john@example.com",
            "subject": "Meeting update",
        },
    )

    result = await registry.execute_validated(
        "send_email",
        validated_args,
    )

    assert result == {"status": "success"}

    handler.assert_awaited_once_with(
        validated_args
    )

    assert handler.await_args.args[0] is validated_args


@pytest.mark.asyncio
async def test_execute_validated_rejects_wrong_model(
    email_registry,
):
    registry, handler = email_registry

    wrong_model = OtherArguments(
        message="Incorrect argument model"
    )

    with pytest.raises(ToolValidationError):
        await registry.execute_validated(
            "send_email",
            wrong_model,
        )

    handler.assert_not_called()
