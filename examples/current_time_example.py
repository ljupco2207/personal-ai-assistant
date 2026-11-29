import asyncio
import json

from personal_ai_assistant.capstone.time_tool import (
    GetCurrentTimeArgs,
    get_current_time,
)
from personal_ai_assistant.capstone.tool_definitions import (
    GET_CURRENT_TIME_TOOL,
)


async def main():
    print("Tool definition:")
    print(json.dumps(GET_CURRENT_TIME_TOOL, indent=2))

    args = GetCurrentTimeArgs()
    result = await get_current_time(args)

    print("\nTool result:")
    print(result)


if __name__ == "__main__":
    asyncio.run(main())