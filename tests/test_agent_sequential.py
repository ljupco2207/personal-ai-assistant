
import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from pydantic import BaseModel, ConfigDict

from personal_ai_assistant.capstone.agent import Agent
from personal_ai_assistant.capstone.tool_registry import (
    Tool,
    ToolRegistry,
)
from personal_ai_assistant.capstone.security_setup import (
    build_permission_policy,
)


class ReminderArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    task: str


@pytest.mark.asyncio
async def test_side_effecting_tools_execute_sequentially():
    active = 0
    max_active = 0
    execution_order = []

    async def handler(args: ReminderArgs) -> dict:
        nonlocal active, max_active

        active += 1
        max_active = max(max_active, active)

        execution_order.append(f"start:{args.task}")

        await asyncio.sleep(0.01)

        execution_order.append(f"end:{args.task}")
        active -= 1

        return {
            "status": "created",
            "task": args.task,
        }

    registry = ToolRegistry()
    registry.register(
        Tool(
            name="create_reminder",
            description="Create a reminder",
            args_model=ReminderArgs,
            handler=handler,
            deduplicate=True,
            parallel_safe=False,
        )
    )

    client = MagicMock()
    client.messages.create = AsyncMock(
        side_effect=[
            SimpleNamespace(
                stop_reason="tool_use",
                content=[
                    SimpleNamespace(
                        type="tool_use",
                        id="tool_1",
                        name="create_reminder",
                        input={"task": "Call John"},
                    ),
                    SimpleNamespace(
                        type="tool_use",
                        id="tool_2",
                        name="create_reminder",
                        input={"task": "Call Sarah"},
                    ),
                ],
            ),
            SimpleNamespace(
                stop_reason="end_turn",
                content=[
                    SimpleNamespace(
                        type="text",
                        text="Both reminders created.",
                    )
                ],
            ),
        ]
    )

    agent = Agent(
        client=client,
        registry=registry,
        max_steps=3,
        permission_policy=build_permission_policy()
    )

    result = await agent.run(
        "Create two reminders"
    )

    assert result == "Both reminders created."

    # Only one handler may be active at a time.
    assert max_active == 1

    # Both distinct reminders must execute.
    assert execution_order == [
        "start:Call John",
        "end:Call John",
        "start:Call Sarah",
        "end:Call Sarah",
    ]
