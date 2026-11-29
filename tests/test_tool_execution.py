import pytest
from pydantic import ValidationError

from personal_ai_assistant.capstone.reminder_tool import (
    CreateReminderArgs,
    create_reminder,
)


@pytest.mark.asyncio
async def test_create_reminder_returns_expected_result():
    args = CreateReminderArgs(
        task="Call John",
        date="tomorrow at 10 AM",
    )

    result = await create_reminder(args)

    assert result == {
        "status": "created",
        "task": "Call John",
        "date": "tomorrow at 10 AM",
    }


def test_create_reminder_rejects_empty_task():
    with pytest.raises(ValidationError):
        CreateReminderArgs(
            task="",
            date="tomorrow",
        )


def test_create_reminder_rejects_extra_fields():
    with pytest.raises(ValidationError):
        CreateReminderArgs.model_validate({
            "task": "Call John",
            "date": "tomorrow",
            "priority": "high",
        })