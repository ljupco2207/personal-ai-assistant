from personal_ai_assistant.capstone.reminder_tool import (
    CreateReminderArgs,
)
from personal_ai_assistant.capstone.time_tool import (
    GetCurrentTimeArgs
)


CREATE_REMINDER_TOOL = {
    "name": "create_reminder",
    "description": (
        "Create a reminder when the user asks to "
        "remember a task or be notified later."
    ),
    "input_schema": CreateReminderArgs.model_json_schema(),
}

GET_CURRENT_TIME_TOOL = {
    "name": "get_current_time",
    "description": (
        "Get the current date and time from the "
        "application's local environment."
    ),
    "input_schema": GetCurrentTimeArgs.model_json_schema(),
}