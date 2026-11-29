
import asyncio

from unittest.mock import AsyncMock

import pytest

from pydantic import BaseModel

from personal_ai_assistant.capstone.tool_registry import (
    Tool,
    ToolRegistry,
)

from personal_ai_assistant.capstone.tool_errors import (
    ToolExecutionError,
    ToolTimeoutError,
)


class EmptyArguments(BaseModel):
    pass


def make_registry(
    handler,
    timeout_seconds: float = 5.0,
) -> ToolRegistry:

    registry = ToolRegistry()

    registry.register(
        Tool(
            name="test_tool",
            description="Test execution timeout",
            args_model=EmptyArguments,
            handler=handler,
            timeout_seconds=timeout_seconds,
        )
    )

    return registry


# 1. Successful execution

@pytest.mark.asyncio
async def test_tool_completes_before_timeout():

    handler = AsyncMock(
        return_value={"success": True}
    )

    registry = make_registry(handler)

    result = await registry.execute(
        "test_tool",
        {},
    )

    assert result == {"success": True}

    handler.assert_awaited_once()


# 2. Registry execution timeout

@pytest.mark.asyncio
async def test_tool_exceeds_timeout():

    never_finished = asyncio.Event()

    async def handler(arguments):

        await never_finished.wait()

        return {"success": True}

    registry = make_registry(
        handler,
        timeout_seconds=0.05,
    )

    with pytest.raises(ToolTimeoutError):

        await asyncio.wait_for(
            registry.execute("test_tool", {}),
            timeout=5.0,
        )


# 3. Original timeout exception is preserved

@pytest.mark.asyncio
async def test_timeout_preserves_original_exception():

    never_finished = asyncio.Event()

    async def handler(arguments):

        await never_finished.wait()

        return {"success": True}

    registry = make_registry(
        handler,
        timeout_seconds=0.05,
    )

    with pytest.raises(ToolTimeoutError) as error:

        await asyncio.wait_for(
            registry.execute("test_tool", {}),
            timeout=5.0,
        )

    assert isinstance(
        error.value.__cause__,
        TimeoutError,
    )


# 4. Internal handler timeout is distinguished

@pytest.mark.asyncio
async def test_internal_handler_timeout():

    handler = AsyncMock(
        side_effect=TimeoutError(
            "Internal HTTP timeout"
        )
    )

    registry = make_registry(handler)

    with pytest.raises(ToolExecutionError) as error:

        await registry.execute(
            "test_tool",
            {},
        )

    assert not isinstance(
        error.value,
        ToolTimeoutError,
    )

    assert isinstance(
        error.value.__cause__,
        TimeoutError,
    )


# 5. Generic execution failure remains unchanged

@pytest.mark.asyncio
async def test_generic_execution_failure():

    handler = AsyncMock(
        side_effect=RuntimeError(
            "Internal service failure"
        )
    )

    registry = make_registry(handler)

    with pytest.raises(ToolExecutionError) as error:

        await registry.execute(
            "test_tool",
            {},
        )

    assert not isinstance(
        error.value,
        ToolTimeoutError,
    )

    assert isinstance(
        error.value.__cause__,
        RuntimeError,
    )


# 6. Timeout also protects execute_validated

@pytest.mark.asyncio
async def test_validated_execution_has_timeout():

    never_finished = asyncio.Event()

    async def handler(arguments):

        await never_finished.wait()

        return {"success": True}

    registry = make_registry(
        handler,
        timeout_seconds=0.05,
    )

    validated_args = registry.validate_arguments(
        "test_tool",
        {},
    )

    with pytest.raises(ToolTimeoutError):

        await asyncio.wait_for(
            registry.execute_validated(
                "test_tool",
                validated_args,
            ),
            timeout=5.0,
        )


# 7. Suppressed cancellation is not success

@pytest.mark.asyncio
async def test_suppressed_timeout_cancellation():

    never_finished = asyncio.Event()

    async def handler(arguments):

        try:
            await never_finished.wait()

        except asyncio.CancelledError:
            return {"success": True}

        return {"success": True}

    registry = make_registry(
        handler,
        timeout_seconds=0.05,
    )

    with pytest.raises(ToolTimeoutError):

        await asyncio.wait_for(
            registry.execute("test_tool", {}),
            timeout=5.0,
        )
