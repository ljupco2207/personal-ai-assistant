import asyncio
import logging

from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from personal_ai_assistant.capstone.agent import Agent
from personal_ai_assistant.capstone.observability import (
    current_run_id,
)
from personal_ai_assistant.capstone.tool_registry import (
    ToolRegistry,
)
from personal_ai_assistant.capstone.tool_errors import (
    ToolError,
)


LOGGER_NAME = "personal_ai_assistant.agent"


def make_agent() -> Agent:
    client = Mock()

    client.messages.create = AsyncMock(
        return_value=SimpleNamespace(
            stop_reason="end_turn",
            content=[
                SimpleNamespace(
                    type="text",
                    text="Completed",
                )
            ],
        )
    )

    return Agent(
        client=client,
        registry=ToolRegistry(),
    )


def get_events(caplog):
    return [
        record
        for record in caplog.records
        if hasattr(record, "event")
    ]


@pytest.mark.asyncio
async def test_agent_lifecycle_logging(caplog):
    agent = make_agent()

    with caplog.at_level(logging.INFO, logger=LOGGER_NAME):
        result = await agent.run("Hello")

    events = get_events(caplog)
    names = [record.event for record in events]

    assert result == "Completed"
    assert names == [
        "agent_run_started",
        "agent_step_started",
        "agent_run_completed",
    ]

    assert events[-1].duration_ms >= 0


@pytest.mark.asyncio
async def test_run_id_correlation(caplog):
    agent = make_agent()

    with caplog.at_level(logging.INFO, logger=LOGGER_NAME):
        await agent.run("Hello")

    events = get_events(caplog)

    assert events

    run_ids = {
        record.run_id
        for record in events
    }

    assert len(run_ids) == 1
    assert None not in run_ids


@pytest.mark.asyncio
async def test_concurrent_run_ids_are_isolated(caplog):
    agent = make_agent()

    observed_ids = []
    both_started = asyncio.Event()

    async def mock_create(**kwargs):
        before = current_run_id.get()

        observed_ids.append(before)

        if len(observed_ids) == 2:
            both_started.set()

        await asyncio.wait_for(
            both_started.wait(),
            timeout=5,
        )

        assert current_run_id.get() == before

        return SimpleNamespace(
            stop_reason="end_turn",
            content=[
                SimpleNamespace(
                    type="text",
                    text="Completed",
                )
            ],
        )

    agent.client.messages.create.side_effect = mock_create

    with caplog.at_level(logging.INFO, logger=LOGGER_NAME):
        await asyncio.gather(
            agent.run("First request"),
            agent.run("Second request"),
        )

    assert len(set(observed_ids)) == 2
    assert None not in observed_ids

    events = get_events(caplog)

    for run_id in observed_ids:
        names = [
            record.event
            for record in events
            if record.run_id == run_id
        ]

        assert names == [
            "agent_run_started",
            "agent_step_started",
            "agent_run_completed",
        ]


@pytest.mark.asyncio
async def test_tool_failure_logging(caplog):
    agent = make_agent()

    with caplog.at_level(logging.INFO, logger=LOGGER_NAME):
        with pytest.raises(ToolError):
            await agent._execute_tool(
                name="unknown_tool",
                arguments={},
                cache={},
            )

    events = get_events(caplog)

    failures = [
        record
        for record in events
        if record.event == "tool_request_failed"
    ]

    assert len(failures) == 1

    failure = failures[0]

    assert failure.levelno == logging.WARNING
    assert failure.duration_ms >= 0
    assert failure.error_code


@pytest.mark.asyncio
async def test_run_context_is_restored():
    agent = make_agent()

    token = current_run_id.set("parent_run")

    try:
        await agent.run("Hello")

        assert current_run_id.get() == "parent_run"

        agent.client.messages.create.side_effect = (
            RuntimeError("Simulated failure")
        )

        with pytest.raises(RuntimeError):
            await agent.run("Fail")

        assert current_run_id.get() == "parent_run"

    finally:
        current_run_id.reset(token)