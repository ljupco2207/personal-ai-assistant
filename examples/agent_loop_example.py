
import asyncio

from anthropic import AsyncAnthropic
from dotenv import load_dotenv

from personal_ai_assistant.capstone.agent import Agent
from personal_ai_assistant.capstone.tool_setup import (
    build_tool_registry,
)
from personal_ai_assistant.capstone.security_setup import (
    build_permission_policy,
)
from personal_ai_assistant.capstone.context_manager import (
    ContextManager,
)
from personal_ai_assistant.capstone.console_approval import (
    ConsoleApprovalHandler,
)

load_dotenv()


async def main() -> None:
    client = AsyncAnthropic()
    registry = build_tool_registry()

    agent = Agent(
        client=client,
        registry=registry,
        max_steps=5,
        context_manager=ContextManager(max_turns=10),
        permission_policy=build_permission_policy(),
        approval_handler=ConsoleApprovalHandler(),
    )

    response = await agent.run(
        "Remind me to call John tomorrow at 10 AM."
    )

    print("\nFinal answer:")
    print(response)


if __name__ == "__main__":
    asyncio.run(main())
