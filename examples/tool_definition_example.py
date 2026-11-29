import json

from pydantic import ValidationError
from personal_ai_assistant.capstone.tool_definitions import (
    CREATE_REMINDER_TOOL,
)
from personal_ai_assistant.capstone.reminder_tool import (
    CreateReminderArgs,
)


def main():
    try:
        args = CreateReminderArgs.model_validate({
            "task": "Call John",
            "date": "tomorrow",
            "priority": "high",
        })

        print(args)

    except ValidationError as error:
        print(error)


if __name__ == "__main__":
    main()