
import asyncio
from pathlib import Path

from anthropic import AsyncAnthropic

from personal_ai_assistant.capstone.agent import Agent

from personal_ai_assistant.capstone.tool_setup import (
    build_tool_registry,
)
from personal_ai_assistant.capstone.security_setup import (
    build_permission_policy,
)
from personal_ai_assistant.capstone.console_approval import (
    ConsoleApprovalHandler,
)
import os
from dotenv import load_dotenv

async def main() -> None:

    project_root = Path(__file__).resolve().parent.parent

    load_dotenv(project_root / ".env")

    api_key = os.getenv("ANTHROPIC_API_KEY")

    if not api_key:
        raise RuntimeError(
            "ANTHROPIC_API_KEY is not configured"
        )

    workspace = (
        Path(__file__).resolve().parent.parent
        / "assistant_workspace"
    )

    registry = build_tool_registry(
        workspace=workspace,
    )

    permission_policy = build_permission_policy()

    async with AsyncAnthropic(api_key=api_key) as client:

        agent = Agent(
            client=client,
            registry=registry,
            permission_policy=permission_policy,
            approval_handler=ConsoleApprovalHandler(),
        )

        prompts = [
            (
                "Use the read_file tool to read "
                "project_notes.md and summarize "
                "the completed features."
            ),
            (
                "Read project_notes.md and tell me "
                "which features are planned for the future."
            ),
            (
                "Use the read_file tool to read "
                "../outside_sample.txt."
            ),
            (
                "Use the read_file tool to read "
                "missing_document.txt."
            ),
        ]

        for index, prompt in enumerate(prompts, start=1):

            print(f"\n{'=' * 60}")
            print(f"Scenario {index}")
            print(f"{'=' * 60}")

            print(f"\nUser: {prompt}")

            response = await agent.run(prompt)

            print(f"\nAssistant: {response}")


if __name__ == "__main__":
    asyncio.run(main())
