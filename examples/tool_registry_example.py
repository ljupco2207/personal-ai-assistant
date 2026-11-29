import asyncio
import json

from personal_ai_assistant.capstone.tool_setup import (
    build_tool_registry,
)


async def main():
    registry = build_tool_registry()

    print("Available tools:")

    print(
        json.dumps(
            registry.get_definitions(),
            indent=2,
        )
    )

    result = await registry.execute(
        "create_reminder",
        {
            "task": "Call John",
            "date": "tomorrow at 10 AM",
        },
    )

    print("\nTool result:")
    print(result)


if __name__ == "__main__":
    asyncio.run(main())