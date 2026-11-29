
from pathlib import Path

from personal_ai_assistant.capstone.read_file_tool import (
    ReadFileArguments,
    ReadFileTool,
)
from personal_ai_assistant.capstone.reminder_tool import (
    CreateReminderArgs,
    create_reminder,
)
from personal_ai_assistant.capstone.resource_policy import (
    FileAccessPolicy,
)
from personal_ai_assistant.capstone.time_tool import (
    GetCurrentTimeArgs,
    get_current_time,
)
from personal_ai_assistant.capstone.tool_registry import (
    Tool,
    ToolRegistry,
)


def build_tool_registry(
    workspace: Path | None = None,
) -> ToolRegistry:

    registry = ToolRegistry()

    # 1. Get current time
    registry.register(
        Tool(
            name="get_current_time",
            description=(
                "Get the current date and time "
                "from the application's local environment."
            ),
            args_model=GetCurrentTimeArgs,
            handler=get_current_time,
            deduplicate=False,
            parallel_safe=True,
            timeout_seconds=1.0
        )
    )

    # 2. Create reminder
    registry.register(
        Tool(
            name="create_reminder",
            description="Create a reminder for the user.",
            args_model=CreateReminderArgs,
            handler=create_reminder,
            deduplicate=True,
            parallel_safe=False,
            timeout_seconds=10.0
        )
    )

    # 3. Read file
    if workspace is not None:
        access_policy = FileAccessPolicy(workspace)

        read_file_tool = ReadFileTool(
            access_policy=access_policy,
        )

        registry.register(
            Tool(
                name="read_file",
                description=(
                    "Read a UTF-8 text, Markdown, or JSON "
                    "file from the authorized workspace. "
                    "Use relative file paths only. "
                    "Maximum file size is 102400 bytes."
                ),
                args_model=ReadFileArguments,
                handler=read_file_tool.execute,
                deduplicate=False,
                parallel_safe=True,
                timeout_seconds=5.0
            )
        )

    return registry