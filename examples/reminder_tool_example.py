import asyncio

from personal_ai_assistant.capstone.reminder_tool import (
    CreateReminderArgs,
    create_reminder,
)


async def main():
    args = CreateReminderArgs(
        task="Call John",
        date="tomorrow at 10 AM",
    )

    result = await create_reminder(args)
    print(result)


if __name__ == "__main__":
    asyncio.run(main())