import asyncio
import json

from anthropic import AsyncAnthropic
from dotenv import load_dotenv
from pydantic import ValidationError

from personal_ai_assistant.capstone.tool_setup import (
    build_tool_registry,
)
from personal_ai_assistant.capstone.tool_errors import ToolError
from personal_ai_assistant.capstone.tool_results import format_tool_error

load_dotenv()

MODEL = "claude-haiku-4-5"


async def main():
    client = AsyncAnthropic()
    registry = build_tool_registry()

    messages = [
        {
            "role": "user",
            "content": "What time is it right now?",
        }
    ]

    response = await client.messages.create(
        model=MODEL,
        max_tokens=1024,
        tools=registry.get_definitions(),
        tool_choice={
            "type": "auto",
            "disable_parallel_tool_use": True,
        },
        messages=messages,
    )

    print("Stop reason:", response.stop_reason)

    if response.stop_reason != "tool_use":
        for block in response.content:
            if block.type == "text":
                print(block.text)
        return

    tool_results = []

    for block in response.content:
        if block.type != "tool_use":
            continue

        print("Tool selected:", block.name)
        print("Arguments:", block.input)

        try:
            result = await registry.execute(
                block.name,
                block.input,
            )

            tool_results.append({
                "type": "tool_result",
                "tool_use_id": block.id,
                "content": json.dumps(result),
            })

        except ToolError as error:
            tool_results.append({
                "type": "tool_result",
                "tool_use_id": block.id,
                "content": json.dumps(format_tool_error(error)),
                "is_error": True,
            })

    messages.append({
        "role": "assistant",
        "content": response.content,
    })

    messages.append({
        "role": "user",
        "content": tool_results,
    })

    final_response = await client.messages.create(
        model=MODEL,
        max_tokens=1024,
        tools=registry.get_definitions(),
        tool_choice={"type": "none"},
        messages=messages,
    )

    print("\nClaude's final answer:")

    for block in final_response.content:
        if block.type == "text":
            print(block.text)


if __name__ == "__main__":
    asyncio.run(main())