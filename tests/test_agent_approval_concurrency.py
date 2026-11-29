
import asyncio
import json

from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from pydantic import BaseModel

from personal_ai_assistant.capstone.agent import Agent

from personal_ai_assistant.capstone.tool_registry import (
    Tool,
    ToolRegistry,
)

from personal_ai_assistant.capstone.tool_permissions import (
    ToolPermission,
    ToolPermissionPolicy,
)


TEST_TIMEOUT = 5


class EmptyArguments(BaseModel):
    pass


def make_block(name: str, block_id: str):
    return SimpleNamespace(
        type="tool_use",
        name=name,
        id=block_id,
        input={},
    )


def register_tool(
    registry: ToolRegistry,
    name: str,
    handler,
    parallel_safe: bool = True,
) -> None:

    registry.register(
        Tool(
            name=name,
            description=f"Test tool {name}",
            args_model=EmptyArguments,
            handler=handler,
            deduplicate=False,
            parallel_safe=parallel_safe,
        )
    )


def make_agent(
    registry: ToolRegistry,
    permissions: dict[str, ToolPermission],
    approval_handler=None,
) -> Agent:

    return Agent(
        client=Mock(),
        registry=registry,
        permission_policy=ToolPermissionPolicy(
            permissions
        ),
        approval_handler=approval_handler,
    )


async def wait_for_event(
    event: asyncio.Event,
) -> None:

    await asyncio.wait_for(
        event.wait(),
        timeout=TEST_TIMEOUT,
    )


async def cleanup_task(
    task: asyncio.Task,
) -> None:

    if not task.done():
        task.cancel()

    await asyncio.gather(
        task,
        return_exceptions=True,
    )


# 1. AUTO tools execute concurrently

@pytest.mark.asyncio
async def test_auto_tools_execute_concurrently():

    registry = ToolRegistry()

    a_started = asyncio.Event()
    b_started = asyncio.Event()
    release = asyncio.Event()

    async def tool_a(arguments):
        a_started.set()
        await release.wait()
        return {"tool": "a"}

    async def tool_b(arguments):
        b_started.set()
        await release.wait()
        return {"tool": "b"}

    register_tool(registry, "a", tool_a)
    register_tool(registry, "b", tool_b)

    agent = make_agent(
        registry,
        {
            "a": ToolPermission.AUTO,
            "b": ToolPermission.AUTO,
        },
    )

    task = asyncio.create_task(
        agent._execute_tool_blocks(
            [
                make_block("a", "1"),
                make_block("b", "2"),
            ],
            {},
        )
    )

    try:
        await wait_for_event(a_started)
        await wait_for_event(b_started)

        assert not task.done()

        release.set()

        results = await asyncio.wait_for(
            task,
            timeout=TEST_TIMEOUT,
        )

        assert len(results) == 2

    finally:
        await cleanup_task(task)


# 2-4. Complete approval barrier lifecycle

@pytest.mark.asyncio
async def test_approval_barrier_lifecycle():

    registry = ToolRegistry()

    a_started = asyncio.Event()
    b_started = asyncio.Event()

    release_first_batch = asyncio.Event()

    approval_started = asyncio.Event()
    release_approval = asyncio.Event()

    c_started = asyncio.Event()
    release_c = asyncio.Event()

    d_started = asyncio.Event()
    e_started = asyncio.Event()

    release_second_batch = asyncio.Event()

    completed = set()

    async def tool_a(arguments):
        a_started.set()
        await release_first_batch.wait()
        completed.add("a")
        return {"tool": "a"}

    async def tool_b(arguments):
        b_started.set()
        await release_first_batch.wait()
        completed.add("b")
        return {"tool": "b"}

    async def tool_c(arguments):
        c_started.set()
        await release_c.wait()
        completed.add("c")
        return {"tool": "c"}

    async def tool_d(arguments):
        d_started.set()
        await release_second_batch.wait()
        return {"tool": "d"}

    async def tool_e(arguments):
        e_started.set()
        await release_second_batch.wait()
        return {"tool": "e"}

    async def approve(request):

        assert completed == {"a", "b"}

        approval_started.set()

        await release_approval.wait()

        return True

    approval_handler = Mock()
    approval_handler.approve = AsyncMock(
        side_effect=approve
    )

    register_tool(registry, "a", tool_a)
    register_tool(registry, "b", tool_b)
    register_tool(registry, "c", tool_c)
    register_tool(registry, "d", tool_d)
    register_tool(registry, "e", tool_e)

    agent = make_agent(
        registry,
        {
            "a": ToolPermission.AUTO,
            "b": ToolPermission.AUTO,
            "c": ToolPermission.APPROVAL,
            "d": ToolPermission.AUTO,
            "e": ToolPermission.AUTO,
        },
        approval_handler,
    )

    blocks = [
        make_block("a", "1"),
        make_block("b", "2"),
        make_block("c", "3"),
        make_block("d", "4"),
        make_block("e", "5"),
    ]

    task = asyncio.create_task(
        agent._execute_tool_blocks(
            blocks,
            {},
        )
    )

    try:
        # Phase 1: Both AUTO tools must start.

        await wait_for_event(a_started)
        await wait_for_event(b_started)

        assert not approval_started.is_set()
        assert not c_started.is_set()
        assert not d_started.is_set()
        assert not e_started.is_set()

        # Phase 2: Finish the first batch.

        release_first_batch.set()

        await wait_for_event(approval_started)

        assert completed == {"a", "b"}

        assert not c_started.is_set()
        assert not d_started.is_set()
        assert not e_started.is_set()

        # Phase 3: Approve tool C.

        release_approval.set()

        await wait_for_event(c_started)

        assert not d_started.is_set()
        assert not e_started.is_set()

        # Phase 4: Complete tool C.

        release_c.set()

        await wait_for_event(d_started)
        await wait_for_event(e_started)

        assert "c" in completed

        # Phase 5: Complete the second batch.

        release_second_batch.set()

        results = await asyncio.wait_for(
            task,
            timeout=TEST_TIMEOUT,
        )

        assert len(results) == 5

        assert all(
            not result.get("is_error", False)
            for result in results
        )

        assert [
            result["tool_use_id"]
            for result in results
        ] == ["1", "2", "3", "4", "5"]

        approval_handler.approve.assert_awaited_once()

    finally:
        await cleanup_task(task)


# 5. Multiple approvals execute sequentially

@pytest.mark.asyncio
async def test_multiple_approvals_are_sequential():

    registry = ToolRegistry()

    first_approval_started = asyncio.Event()
    second_approval_started = asyncio.Event()

    release_first_approval = asyncio.Event()
    release_first_tool = asyncio.Event()

    first_tool_started = asyncio.Event()
    first_tool_completed = asyncio.Event()

    async def first_tool(arguments):

        first_tool_started.set()

        await release_first_tool.wait()

        first_tool_completed.set()

        return {"tool": "first"}

    async def second_tool(arguments):
        return {"tool": "second"}

    async def approve(request):

        if request.tool_name == "first":

            first_approval_started.set()

            await release_first_approval.wait()

        else:

            second_approval_started.set()

            assert first_tool_completed.is_set()

        return True

    approval_handler = Mock()

    approval_handler.approve = AsyncMock(
        side_effect=approve
    )

    register_tool(
        registry,
        "first",
        first_tool,
    )

    register_tool(
        registry,
        "second",
        second_tool,
    )

    agent = make_agent(
        registry,
        {
            "first": ToolPermission.APPROVAL,
            "second": ToolPermission.APPROVAL,
        },
        approval_handler,
    )

    task = asyncio.create_task(
        agent._execute_tool_blocks(
            [
                make_block("first", "1"),
                make_block("second", "2"),
            ],
            {},
        )
    )

    try:
        await wait_for_event(
            first_approval_started
        )

        assert not second_approval_started.is_set()

        release_first_approval.set()

        await wait_for_event(
            first_tool_started
        )

        assert not second_approval_started.is_set()

        release_first_tool.set()

        await wait_for_event(
            second_approval_started
        )

        results = await asyncio.wait_for(
            task,
            timeout=TEST_TIMEOUT,
        )

        assert len(results) == 2

        assert all(
            not result.get("is_error", False)
            for result in results
        )

        assert (
            approval_handler.approve.await_count
            == 2
        )

    finally:
        await cleanup_task(task)


# 6. Results preserve original request order

@pytest.mark.asyncio
async def test_results_preserve_request_order():

    registry = ToolRegistry()

    second_completed = asyncio.Event()

    completion_order = []

    async def first_tool(arguments):

        await second_completed.wait()

        completion_order.append("first")

        return {"tool": "first"}

    async def second_tool(arguments):

        completion_order.append("second")

        second_completed.set()

        return {"tool": "second"}

    register_tool(
        registry,
        "first",
        first_tool,
    )

    register_tool(
        registry,
        "second",
        second_tool,
    )

    agent = make_agent(
        registry,
        {
            "first": ToolPermission.AUTO,
            "second": ToolPermission.AUTO,
        },
    )

    results = await asyncio.wait_for(
        agent._execute_tool_blocks(
            [
                make_block("first", "1"),
                make_block("second", "2"),
            ],
            {},
        ),
        timeout=TEST_TIMEOUT,
    )

    assert completion_order == [
        "second",
        "first",
    ]

    assert [
        result["tool_use_id"]
        for result in results
    ] == ["1", "2"]

    assert json.loads(
        results[0]["content"]
    ) == {"tool": "first"}

    assert json.loads(
        results[1]["content"]
    ) == {"tool": "second"}


# 7. Rejected approval never executes the handler

@pytest.mark.asyncio
async def test_rejected_approval_never_executes_tool():

    registry = ToolRegistry()

    tool_handler = AsyncMock(
        return_value={"success": True}
    )

    approval_handler = Mock()
    approval_handler.approve = AsyncMock(
        return_value=False
    )

    register_tool(
        registry,
        "sensitive_tool",
        tool_handler,
    )

    agent = make_agent(
        registry,
        {
            "sensitive_tool": ToolPermission.APPROVAL,
        },
        approval_handler,
    )

    results = await agent._execute_tool_blocks(
        [
            make_block("sensitive_tool", "1"),
        ],
        {},
    )

    tool_handler.assert_not_awaited()

    approval_handler.approve.assert_awaited_once()

    assert len(results) == 1
    assert results[0]["is_error"] is True

    content = json.loads(results[0]["content"])

    assert content["status"] == "error"

    assert (
        content["error"]["code"]
        == "TOOL_APPROVAL_REJECTED"
    )


# 8. Subsequent tools wait for rejection,
# then continue executing

@pytest.mark.asyncio
async def test_rejection_releases_approval_barrier():

    registry = ToolRegistry()

    approval_started = asyncio.Event()
    release_approval = asyncio.Event()
    next_tool_started = asyncio.Event()

    sensitive_handler = AsyncMock(
        return_value={"success": True}
    )

    async def next_tool(arguments):

        next_tool_started.set()

        return {"tool": "next"}

    async def approve(request):

        approval_started.set()

        await release_approval.wait()

        return False

    approval_handler = Mock()
    approval_handler.approve = AsyncMock(
        side_effect=approve
    )

    register_tool(
        registry,
        "sensitive",
        sensitive_handler,
    )

    register_tool(
        registry,
        "next",
        next_tool,
    )

    agent = make_agent(
        registry,
        {
            "sensitive": ToolPermission.APPROVAL,
            "next": ToolPermission.AUTO,
        },
        approval_handler,
    )

    task = asyncio.create_task(
        agent._execute_tool_blocks(
            [
                make_block("sensitive", "1"),
                make_block("next", "2"),
            ],
            {},
        )
    )

    try:
        await wait_for_event(approval_started)

        assert not next_tool_started.is_set()

        sensitive_handler.assert_not_awaited()

        release_approval.set()

        await wait_for_event(next_tool_started)

        results = await asyncio.wait_for(
            task,
            timeout=TEST_TIMEOUT,
        )

        sensitive_handler.assert_not_awaited()

        assert results[0]["is_error"] is True

        assert not results[1].get(
            "is_error",
            False,
        )

    finally:
        await cleanup_task(task)


# 9. DENY permission cannot be bypassed
# by parallel-safe configuration

@pytest.mark.asyncio
async def test_denied_parallel_safe_tool_never_executes():

    registry = ToolRegistry()

    tool_handler = AsyncMock(
        return_value={"success": True}
    )

    approval_handler = Mock()
    approval_handler.approve = AsyncMock(
        return_value=True
    )

    register_tool(
        registry,
        "denied_tool",
        tool_handler,
        parallel_safe=True,
    )

    agent = make_agent(
        registry,
        {
            "denied_tool": ToolPermission.DENY,
        },
        approval_handler,
    )

    results = await agent._execute_tool_blocks(
        [
            make_block("denied_tool", "1"),
        ],
        {},
    )

    tool_handler.assert_not_awaited()

    approval_handler.approve.assert_not_awaited()

    assert results[0]["is_error"] is True

    content = json.loads(results[0]["content"])

    assert (
        content["error"]["code"]
        == "TOOL_PERMISSION_DENIED"
    )


# 10. Result ordering survives mixed outcomes

@pytest.mark.asyncio
async def test_result_order_with_mixed_outcomes():

    registry = ToolRegistry()

    auto_handler = AsyncMock(
        return_value={"success": True}
    )

    approval_tool_handler = AsyncMock(
        return_value={"success": True}
    )

    denied_handler = AsyncMock(
        return_value={"success": True}
    )

    approval_handler = Mock()
    approval_handler.approve = AsyncMock(
        return_value=False
    )

    register_tool(
        registry,
        "auto",
        auto_handler,
    )

    register_tool(
        registry,
        "approval",
        approval_tool_handler,
    )

    register_tool(
        registry,
        "denied",
        denied_handler,
    )

    agent = make_agent(
        registry,
        {
            "auto": ToolPermission.AUTO,
            "approval": ToolPermission.APPROVAL,
            "denied": ToolPermission.DENY,
        },
        approval_handler,
    )

    results = await agent._execute_tool_blocks(
        [
            make_block("auto", "1"),
            make_block("approval", "2"),
            make_block("denied", "3"),
            make_block("auto", "4"),
        ],
        {},
    )

    assert [
        result["tool_use_id"]
        for result in results
    ] == ["1", "2", "3", "4"]

    assert [
        result.get("is_error", False)
        for result in results
    ] == [False, True, True, False]

    assert auto_handler.await_count == 2

    approval_tool_handler.assert_not_awaited()

    denied_handler.assert_not_awaited()

    approval_handler.approve.assert_awaited_once()

    rejected_content = json.loads(
        results[1]["content"]
    )

    denied_content = json.loads(
        results[2]["content"]
    )

    assert (
        rejected_content["error"]["code"]
        == "TOOL_APPROVAL_REJECTED"
    )

    assert (
        denied_content["error"]["code"]
        == "TOOL_PERMISSION_DENIED"
    )


# 11. Approval handler failure is isolated

@pytest.mark.asyncio
async def test_approval_failure_does_not_stop_next_tool():

    registry = ToolRegistry()

    sensitive_handler = AsyncMock(
        return_value={"success": True}
    )

    next_handler = AsyncMock(
        return_value={"tool": "next"}
    )

    approval_handler = Mock()

    approval_handler.approve = AsyncMock(
        side_effect=RuntimeError(
            "Internal approval service failure"
        )
    )

    register_tool(
        registry,
        "sensitive",
        sensitive_handler,
    )

    register_tool(
        registry,
        "next",
        next_handler,
    )

    agent = make_agent(
        registry,
        {
            "sensitive": ToolPermission.APPROVAL,
            "next": ToolPermission.AUTO,
        },
        approval_handler,
    )

    results = await agent._execute_tool_blocks(
        [
            make_block("sensitive", "1"),
            make_block("next", "2"),
        ],
        {},
    )

    sensitive_handler.assert_not_awaited()

    next_handler.assert_awaited_once()

    assert results[0]["is_error"] is True

    content = json.loads(results[0]["content"])

    assert (
        content["error"]["code"]
        == "TOOL_APPROVAL_FAILED"
    )

    assert (
        "Internal approval service failure"
        not in results[0]["content"]
    )

    assert not results[1].get(
        "is_error",
        False,
    )
