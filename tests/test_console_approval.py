
from unittest.mock import patch

import pytest

from personal_ai_assistant.capstone.approval import (
    ApprovalRequest,
)
from personal_ai_assistant.capstone.console_approval import (
    ConsoleApprovalHandler,
)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("answer", "expected"),
    [
        ("y", True),
        ("yes", True),
        ("YES", True),
        (" Y ", True),
        ("n", False),
        ("no", False),
        ("", False),
        ("maybe", False),
    ],
)
async def test_console_approval_decision(
    answer,
    expected,
):
    handler = ConsoleApprovalHandler()

    request = ApprovalRequest.create(
        tool_name="send_email",
        arguments={
            "recipient": "john@example.com",
        },
    )

    with patch(
        "builtins.input",
        return_value=answer,
    ):
        result = await handler.approve(request)

    assert result is expected


@pytest.mark.asyncio
async def test_console_approval_displays_action(capsys):
    handler = ConsoleApprovalHandler()

    request = ApprovalRequest.create(
        tool_name="send_email",
        arguments={
            "recipient": "john@example.com",
            "subject": "Meeting update",
        },
    )

    with patch(
        "builtins.input",
        return_value="yes",
    ):
        await handler.approve(request)

    output = capsys.readouterr().out

    assert "send_email" in output
    assert "john@example.com" in output
    assert "Meeting update" in output


@pytest.mark.asyncio
async def test_console_approval_rejects_eof():
    handler = ConsoleApprovalHandler()

    request = ApprovalRequest.create(
        tool_name="send_email",
        arguments={},
    )

    with patch(
        "builtins.input",
        side_effect=EOFError,
    ):
        result = await handler.approve(request)

    assert result is False


@pytest.mark.asyncio
async def test_console_approval_rejects_keyboard_interrupt():
    handler = ConsoleApprovalHandler()

    request = ApprovalRequest.create(
        tool_name="send_email",
        arguments={},
    )

    with patch(
        "builtins.input",
        side_effect=KeyboardInterrupt,
    ):
        result = await handler.approve(request)

    assert result is False
