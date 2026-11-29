from pydantic import BaseModel, ConfigDict, Field


class CreateReminderArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    task: str = Field(
        min_length=1,
        description="The task the user wants to remember",
    )

    date: str = Field(
        min_length=1,
        description="When the reminder should occur",
    )


async def create_reminder(
    args: CreateReminderArgs,
) -> dict[str, str]:
    return {
        "status": "created",
        "task": args.task,
        "date": args.date,
    }