
import asyncio

import pytest

from pydantic import BaseModel

from personal_ai_assistant.capstone.tool_registry import (
    Tool,
    ToolRegistry,
)


TEST_TIMEOUT = 5.0


class EmptyArguments(BaseModel):
    pass


def make_registry(handler) -> ToolRegistry:

    registry = ToolRegistry()

    registry.register(
        Tool(
            name="test_tool",
            description="Test cancellation",
            args_model=EmptyArguments,
            handler=handler,
            timeout_seconds=30.0,
        )
    )

    return registry


async def cleanup_task(task: asyncio.Task) -> None:

    if not task.done():
        task.cancel()

    await asyncio.gather(
        task,
        return_exceptions=True,
    )


@pytest.mark.asyncio
async def test_external_cancellation_propagates():

    started = asyncio.Event()
    never_finished = asyncio.Event()

    async def handler(arguments):

        started.set()

        await never_finished.wait()

        return {"success": True}

    registry = make_registry(handler)

    task = asyncio.create_task(
        registry.execute("test_tool", {})
    )

    try:

        await asyncio.wait_for(
            started.wait(),
            timeout=TEST_TIMEOUT,
        )

        task.cancel()

        with pytest.raises(asyncio.CancelledError):

            await asyncio.wait_for(
                task,
                timeout=TEST_TIMEOUT,
            )

        assert task.cancelled()

    finally:

        await cleanup_task(task)


@pytest.mark.asyncio
async def test_cancellation_executes_cleanup():

    started = asyncio.Event()
    cleaned_up = asyncio.Event()
    never_finished = asyncio.Event()

    async def handler(arguments):

        started.set()

        try:

            await never_finished.wait()

            return {"success": True}

        finally:

            cleaned_up.set()

    registry = make_registry(handler)

    task = asyncio.create_task(
        registry.execute("test_tool", {})
    )

    try:

        await asyncio.wait_for(
            started.wait(),
            timeout=TEST_TIMEOUT,
        )

        task.cancel()

        with pytest.raises(asyncio.CancelledError):

            await asyncio.wait_for(
                task,
                timeout=TEST_TIMEOUT,
            )

        assert cleaned_up.is_set()

    finally:

        await cleanup_task(task)


@pytest.mark.asyncio
async def test_cancellation_does_not_return_success():

    started = asyncio.Event()
    never_finished = asyncio.Event()

    completed = False

    async def handler(arguments):

        nonlocal completed

        started.set()

        await never_finished.wait()

        completed = True

        return {"success": True}

    registry = make_registry(handler)

    task = asyncio.create_task(
        registry.execute("test_tool", {})
    )

    try:

        await asyncio.wait_for(
            started.wait(),
            timeout=TEST_TIMEOUT,
        )

        task.cancel()

        with pytest.raises(asyncio.CancelledError):

            await asyncio.wait_for(
                task,
                timeout=TEST_TIMEOUT,
            )

        assert completed is False

    finally:

        await cleanup_task(task)
