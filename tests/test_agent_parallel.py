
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
from personal_ai_assistant.capstone.tool_permissions import (
    ToolPermission,
    ToolPermissionPolicy,
)


class EmptyArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")


@pytest.mark.asyncio
async def test_parallel_tools_execute_concurrently():
    started = 0
    both_started = asyncio.Event()

    async def handler(args: EmptyArgs) -> dict:
        nonlocal started

        started += 1

        if started == 2:
            both_started.set()

        # Both handlers must start before either finishes.
        await asyncio.wait_for(
            both_started.wait(),
            timeout=1.0,
        )

        return {"status": "success"}

    registry = ToolRegistry()
    registry.register(
        Tool(
            name="read_data",
            description="Read sample data",
            args_model=EmptyArgs,
            handler=handler,
            parallel_safe=True,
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
                        name="read_data",
                        input={},
                    ),
                    SimpleNamespace(
                        type="tool_use",
                        id="tool_2",
                        name="read_data",
                        input={},
                    ),
                ],
            ),
            SimpleNamespace(
                stop_reason="end_turn",
                content=[
                    SimpleNamespace(
                        type="text",
                        text="Both tools completed.",
                    )
                ],
            ),
        ]
    )

    agent = Agent(
        client=client,
        registry=registry,
        max_steps=3,
         permission_policy=ToolPermissionPolicy({
            "read_data": ToolPermission.AUTO,
        }),
    )

    result = await agent.run("Read both data sources")

    assert result == "Both tools completed."
    assert started == 2
    assert client.messages.create.await_count == 2
