
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from anthropic.types import TextBlock, ToolUseBlock

from personal_ai_assistant.capstone.agent import Agent
from personal_ai_assistant.capstone.conversation import Conversation
from personal_ai_assistant.memory.context_budget import ContextBudget
from personal_ai_assistant.memory.conversation_summary import (
    ConversationSummary,
)
from personal_ai_assistant.memory.estimated_token_counter import (
    EstimatedTokenCounter,
)
from personal_ai_assistant.memory.summarization_service import (
    SummarizationService,
)
from personal_ai_assistant.memory.summary_aware_context_manager import (
    SummaryAwareContextManager,
)
from personal_ai_assistant.memory.token_aware_context_manager import (
    TokenAwareContextManager,
    ContextBudgetExceededError,
)


# ---------------------------------------------------------
# Helpers
# ---------------------------------------------------------


def make_response(text: str):
    return SimpleNamespace(
        stop_reason="end_turn",
        content=[
            TextBlock(
                type="text",
                text=text,
            )
        ],
    )


def make_history(turns: int = 10):
    messages = []

    for index in range(turns):
        messages.extend([
            {
                "role": "user",
                "content": f"Question {index}: " + "x" * 300,
            },
            {
                "role": "assistant",
                "content": f"Answer {index}: " + "y" * 300,
            },
        ])

    return messages


def make_summary(
    conversation_id: str,
    count: int = 8,
    content: str = "User prefers Swift.",
    user_id: str = "user_1",
):
    return ConversationSummary(
        user_id=user_id,
        conversation_id=conversation_id,
        content=content,
        summarized_message_count=count,
    )


# ---------------------------------------------------------
# Fixtures
# ---------------------------------------------------------


@pytest.fixture
def client():
    client = MagicMock()
    client.messages.create = AsyncMock(
        return_value=make_response("Final answer")
    )
    return client


@pytest.fixture
def registry():
    registry = MagicMock()
    registry.get_definitions.return_value = []
    return registry


@pytest.fixture
def store():
    store = MagicMock()
    store.get.return_value = None
    store.save.side_effect = lambda summary: setattr(
        store.get, "return_value", summary
    )
    return store


@pytest.fixture
def summarizer():
    summarizer = MagicMock()
    summarizer.summarize = AsyncMock(
        return_value="User prefers Swift."
    )
    return summarizer


@pytest.fixture
def conversation():
    return Conversation(
        id="conversation_1",
        messages=make_history(),
    )


@pytest.fixture
def service(store, summarizer):
    return SummarizationService(
        summarizer=summarizer,
        store=store,
    )


def make_context_manager(
    context_window: int = 2_000,
):
    return TokenAwareContextManager(
        token_counter=EstimatedTokenCounter(),
        budget=ContextBudget(
            context_window=context_window,
            reserved_output_tokens=256,
            safety_margin=100,
        ),
    )


def make_agent(
    client,
    registry,
    service,
    context_window: int = 2_000,
    min_excluded_turns: int = 1,
):
    context_manager = make_context_manager(
        context_window=context_window,
    )

    summary_manager = SummaryAwareContextManager(
        context_manager=context_manager,
        summarization_service=service,
        user_id="user_1",
        min_excluded_turns=min_excluded_turns,
    )

    return Agent(
        client=client,
        registry=registry,
        summary_aware_context_manager=summary_manager,
        max_output_tokens=256,
        max_steps=5,
    )


@pytest.mark.asyncio
async def test_agent_injects_existing_summary(
    client,
    registry,
    service,
    store,
    conversation,
):
    store.get.return_value = make_summary(
        conversation.id
    )

    agent = make_agent(
        client,
        registry,
        service,
        context_window=20_000,
    )

    await agent.run(
        "What do you remember?",
        conversation,
    )

    request = client.messages.create.call_args.kwargs

    assert "User prefers Swift." in request["system"]


@pytest.mark.asyncio
async def test_agent_preserves_original_system_prompt(
    client,
    registry,
    service,
    store,
    conversation,
):
    store.get.return_value = make_summary(
        conversation.id
    )

    agent = make_agent(
        client,
        registry,
        service,
        context_window=20_000,
    )

    await agent.run("Hello", conversation)

    request = client.messages.create.call_args.kwargs

    assert request["system"].startswith(
        Agent.SYSTEM_PROMPT
    )


@pytest.mark.asyncio
async def test_agent_marks_summary_as_untrusted(
    client,
    registry,
    service,
    store,
    conversation,
):
    store.get.return_value = make_summary(
        conversation.id
    )

    agent = make_agent(
        client,
        registry,
        service,
        context_window=20_000,
    )

    await agent.run("Hello", conversation)

    system_prompt = (
        client.messages.create.call_args.kwargs["system"]
    )

    assert "untrusted historical information" in system_prompt


@pytest.mark.asyncio
async def test_agent_does_not_duplicate_summarized_history(
    client,
    registry,
    service,
    store,
    conversation,
):
    store.get.return_value = make_summary(
        conversation.id,
        count=8,
    )

    original_history = list(conversation.messages)

    agent = make_agent(
        client,
        registry,
        service,
        context_window=20_000,
    )

    await agent.run("Hello", conversation)

    messages = (
        client.messages.create.call_args.kwargs["messages"]
    )

    assert messages[:-1] == original_history[8:]
    assert messages[-1]["content"] == "Hello"


# ---------------------------------------------------------
# Automatic summary generation
# ---------------------------------------------------------


@pytest.mark.asyncio
async def test_agent_generates_summary_when_history_is_large(
    client,
    registry,
    service,
    summarizer,
    store,
    conversation,
):
    agent = make_agent(client, registry, service)

    original_history = list(conversation.messages)
    await agent.run("Hello", conversation)

    assert_summary_updates(store, summarizer, original_history, conversation.id)
    saved_summary = store.save.call_args.args[0]
    request = client.messages.create.call_args.kwargs
    assert request["messages"][:-1] == original_history[
        saved_summary.summarized_message_count:
    ]


@pytest.mark.asyncio
async def test_agent_uses_newly_generated_summary(
    client,
    registry,
    service,
    summarizer,
    conversation,
):
    summarizer.summarize.return_value = (
        "User is working on project Neptune."
    )

    agent = make_agent(client, registry, service)

    await agent.run(
        "What is my project?",
        conversation,
    )

    system_prompt = (
        client.messages.create.call_args.kwargs["system"]
    )

    assert "User is working on project Neptune." in system_prompt


@pytest.mark.asyncio
async def test_agent_does_not_summarize_small_history(
    client,
    registry,
    service,
    summarizer,
    store,
):
    conversation = Conversation(
        messages=make_history(turns=1)
    )

    agent = make_agent(client, registry, service)

    await agent.run("Hello", conversation)

    summarizer.summarize.assert_not_awaited()
    store.save.assert_not_called()


@pytest.mark.asyncio
async def test_agent_incrementally_updates_existing_summary(
    client,
    registry,
    service,
    store,
    summarizer,
    conversation,
):
    existing = make_summary(
        conversation.id,
        count=2,
    )

    store.get.return_value = existing

    original_history = list(conversation.messages)

    agent = make_agent(client, registry, service)

    await agent.run("Hello", conversation)

    assert_summary_updates(
        store, summarizer, original_history, conversation.id, existing
    )


# ---------------------------------------------------------
# History preservation
# ---------------------------------------------------------


@pytest.mark.asyncio
async def test_agent_preserves_complete_original_history(
    client,
    registry,
    service,
    conversation,
):
    original_history = list(conversation.messages)

    agent = make_agent(client, registry, service)

    await agent.run("New question", conversation)

    assert conversation.messages[:-2] == original_history

    assert len(conversation.messages) == (
        len(original_history) + 2
    )


@pytest.mark.asyncio
async def test_agent_saves_current_user_message(
    client,
    registry,
    service,
    conversation,
):
    agent = make_agent(client, registry, service)

    await agent.run("New question", conversation)

    assert conversation.messages[-2] == {
        "role": "user",
        "content": "New question",
    }


@pytest.mark.asyncio
async def test_agent_saves_final_assistant_response(
    client,
    registry,
    service,
    conversation,
):
    agent = make_agent(client, registry, service)

    result = await agent.run("Hello", conversation)

    assert result == "Final answer"

    last_message = conversation.messages[-1]

    assert last_message["role"] == "assistant"
    assert last_message["content"][0].text == "Final answer"


@pytest.mark.asyncio
async def test_agent_does_not_summarize_current_turn(
    client,
    registry,
    service,
    summarizer,
    conversation,
):
    agent = make_agent(client, registry, service)

    await agent.run(
        "Unique current user message",
        conversation,
    )

    summarized_messages = [
        message
        for call in summarizer.summarize.await_args_list
        for message in call.kwargs["messages"]
    ]

    assert not any(
        message["content"] == "Unique current user message"
        for message in summarized_messages
    )


# ---------------------------------------------------------
# Tool-calling loop
# ---------------------------------------------------------


@pytest.mark.asyncio
async def test_agent_updates_summary_only_on_first_step(
    client,
    registry,
    service,
    store,
    summarizer,
    conversation,
):
    tool_block = ToolUseBlock(
        type="tool_use",
        id="tool_1",
        name="get_current_time",
        input={},
    )

    responses = iter([
        SimpleNamespace(stop_reason="tool_use", content=[tool_block]),
        make_response("The current time is 10:00."),
    ])
    counts_at_requests = []

    async def respond(**kwargs):
        counts_at_requests.append(summarizer.summarize.await_count)
        return next(responses)

    client.messages.create.side_effect = respond
    original_history = list(conversation.messages)

    agent = make_agent(client, registry, service)

    agent._execute_tool_blocks = AsyncMock(
        return_value=[
            {
                "type": "tool_result",
                "tool_use_id": "tool_1",
                "content": '{"time": "10:00"}',
            }
        ]
    )

    result = await agent.run(
        "What time is it?",
        conversation,
    )

    assert result == "The current time is 10:00."
    assert client.messages.create.await_count == 2

    assert_summary_updates(store, summarizer, original_history, conversation.id)
    assert counts_at_requests == [summarizer.summarize.await_count] * 2


@pytest.mark.asyncio
async def test_agent_preserves_tool_request_and_result(
    client,
    registry,
    service,
    conversation,
):
    tool_block = ToolUseBlock(
        type="tool_use",
        id="tool_1",
        name="get_current_time",
        input={},
    )

    tool_results = [
        {
            "type": "tool_result",
            "tool_use_id": "tool_1",
            "content": '{"time": "10:00"}',
        }
    ]

    client.messages.create.side_effect = [
        SimpleNamespace(
            stop_reason="tool_use",
            content=[tool_block],
        ),
        make_response("It is 10:00."),
    ]

    agent = make_agent(client, registry, service)

    agent._execute_tool_blocks = AsyncMock(
        return_value=tool_results
    )

    await agent.run("What time is it?", conversation)

    second_request = (
        client.messages.create.call_args_list[1].kwargs
    )

    messages = second_request["messages"]

    assert messages[-2]["role"] == "assistant"
    assert messages[-2]["content"][0].id == "tool_1"

    assert messages[-1]["role"] == "user"
    assert messages[-1]["content"] == tool_results

    assert conversation.messages[-3]["content"][0].id == "tool_1"
    assert conversation.messages[-2]["content"] == tool_results


# ---------------------------------------------------------
# Graceful fallback
# ---------------------------------------------------------


@pytest.mark.asyncio
async def test_agent_continues_when_summarizer_fails(
    client,
    registry,
    service,
    summarizer,
    conversation,
):
    summarizer.summarize.side_effect = RuntimeError(
        "Summarization unavailable"
    )

    agent = make_agent(client, registry, service)

    result = await agent.run("Hello", conversation)

    assert result == "Final answer"

    request = client.messages.create.call_args.kwargs

    assert request["system"] == Agent.SYSTEM_PROMPT


@pytest.mark.asyncio
async def test_agent_continues_when_summary_store_fails(
    client,
    registry,
    service,
    store,
    conversation,
):
    store.get.side_effect = RuntimeError(
        "Database unavailable"
    )

    agent = make_agent(client, registry, service)

    result = await agent.run("Hello", conversation)

    assert result == "Final answer"

    client.messages.create.assert_awaited_once()


@pytest.mark.asyncio
async def test_agent_keeps_existing_summary_when_update_fails(
    client,
    registry,
    service,
    store,
    summarizer,
    conversation,
):
    store.get.return_value = make_summary(
        conversation.id,
        count=2,
    )

    summarizer.summarize.side_effect = RuntimeError(
        "Update failed"
    )

    agent = make_agent(client, registry, service)

    result = await agent.run("Hello", conversation)

    assert result == "Final answer"

    system_prompt = (
        client.messages.create.call_args.kwargs["system"]
    )

    assert "User prefers Swift." in system_prompt

    store.save.assert_not_called()


# ---------------------------------------------------------
# Conversation isolation
# ---------------------------------------------------------


@pytest.mark.asyncio
async def test_agent_does_not_use_other_conversation_summary(
    client,
    registry,
    service,
    store,
    conversation,
):
    store.get.return_value = make_summary(
        conversation_id="another_conversation",
        content="Project codename is Neptune.",
    )

    agent = make_agent(client, registry, service)

    await agent.run("Hello", conversation)

    system_prompt = (
        client.messages.create.call_args.kwargs["system"]
    )

    assert "Project codename is Neptune." not in system_prompt


@pytest.mark.asyncio
async def test_agent_does_not_use_other_user_summary(
    client,
    registry,
    service,
    store,
    conversation,
):
    store.get.return_value = make_summary(
        conversation_id=conversation.id,
        user_id="another_user",
        content="Private information from another user.",
    )

    agent = make_agent(client, registry, service)

    await agent.run("Hello", conversation)

    system_prompt = (
        client.messages.create.call_args.kwargs["system"]
    )

    assert "Private information from another user." not in system_prompt


# ---------------------------------------------------------
# Backward compatibility
# ---------------------------------------------------------


@pytest.mark.asyncio
async def test_agent_still_works_without_context_manager(
    client,
    registry,
):
    agent = Agent(
        client=client,
        registry=registry,
    )

    result = await agent.run("Hello")

    assert result == "Final answer"

    request = client.messages.create.call_args.kwargs

    assert request["system"] == Agent.SYSTEM_PROMPT


@pytest.mark.asyncio
async def test_agent_still_supports_token_aware_manager(
    client,
    registry,
    conversation,
):
    agent = Agent(
        client=client,
        registry=registry,
        token_aware_context_manager=make_context_manager(),
        max_output_tokens=256,
    )

    result = await agent.run("Hello", conversation)

    assert result == "Final answer"

    request = client.messages.create.call_args.kwargs

    assert request["system"] == Agent.SYSTEM_PROMPT


def test_agent_rejects_multiple_context_managers(
    client,
    registry,
    service,
):
    context_manager = make_context_manager()

    summary_manager = SummaryAwareContextManager(
        context_manager=context_manager,
        summarization_service=service,
        user_id="user_1",
    )

    with pytest.raises(
        ValueError,
        match="Only one context manager",
    ):
        Agent(
            client=client,
            registry=registry,
            token_aware_context_manager=context_manager,
            summary_aware_context_manager=summary_manager,
            max_output_tokens=256,
        )


def test_agent_rejects_output_above_reserved_budget(
    client,
    registry,
    service,
):
    summary_manager = SummaryAwareContextManager(
        context_manager=make_context_manager(),
        summarization_service=service,
        user_id="user_1",
    )

    with pytest.raises(
        ValueError,
        match="max_output_tokens exceeds reserved",
    ):
        Agent(
            client=client,
            registry=registry,
            summary_aware_context_manager=summary_manager,
            max_output_tokens=512,
        )


# ---------------------------------------------------------
# Iterative summary coverage
# ---------------------------------------------------------


def assert_summary_updates(store, summarizer, history, conversation_id, existing=None):
    calls = summarizer.summarize.await_args_list
    saved = [call.args[0] for call in store.save.call_args_list]
    assert 1 <= len(calls) <= 3
    assert len(saved) == len(calls)
    previous = existing
    for call, summary in zip(calls, saved, strict=True):
        start = previous.summarized_message_count if previous else 0
        end = summary.summarized_message_count
        assert start < end <= len(history)
        assert summary.version == (previous.version + 1 if previous else 1)
        assert summary.conversation_id == conversation_id
        assert summary.user_id == "user_1"
        assert call.kwargs["previous_summary"] == (previous.content if previous else None)
        assert call.kwargs["messages"] == history[start:end]
        previous = summary


@pytest.fixture
def gap_case(service, conversation):
    # Choose a budget where summary instructions force additional trimming.
    # Use the real token selector rather than mocking the coverage arithmetic.
    history = conversation.messages
    current = [{"role": "user", "content": "Hello"}]
    for window in range(1200, 4001, 25):
        manager = SummaryAwareContextManager(
            make_context_manager(window), service, "user_1", min_excluded_turns=1
        )
        kwargs = dict(history=history, current_turn=current,
                      system_prompt=Agent.SYSTEM_PROMPT, tools=[])
        try:
            initial = manager._select_with_summary(**kwargs, summary=None)
            target = len(history) - (len(initial.messages) - len(current))
            if not 0 < target < len(history):
                continue
            first = make_summary(conversation.id, count=target)
            after = manager._select_with_summary(**kwargs, summary=first)
        except ContextBudgetExceededError:
            continue
        if after.has_coverage_gap:
            return manager, dict(conversation_id=conversation.id, **kwargs), first
    pytest.fail("Could not construct a summary coverage gap")


@pytest.mark.asyncio
async def test_summary_repairs_coverage_gap(gap_case, store, summarizer):
    manager, kwargs, first = gap_case
    result = await manager.select(**kwargs)
    assert result.summary_update_count >= 2
    assert not result.has_coverage_gap
    assert result.summary_error is None
    assert_summary_updates(store, summarizer, kwargs["history"], kwargs["conversation_id"])
    assert result.messages == kwargs["history"][result.summarized_message_count:] + kwargs["current_turn"]


@pytest.mark.asyncio
async def test_summary_respects_update_limit(gap_case, summarizer):
    manager, kwargs, first = gap_case
    manager.max_summary_updates = 1
    result = await manager.select(**kwargs)
    assert result.summary_update_count == 1
    assert result.has_coverage_gap
    assert result.summary_error == "SummaryUpdateLimitReached"
    summarizer.summarize.assert_awaited_once()


@pytest.mark.asyncio
async def test_summary_preserves_last_usable_update_on_failure(gap_case, store, summarizer):
    manager, kwargs, first = gap_case
    summarizer.summarize.side_effect = [first.content, RuntimeError("Unavailable")]
    result = await manager.select(**kwargs)
    assert result.summary_updated
    assert result.summary_update_count == 1
    assert result.summary == store.save.call_args.args[0]
    assert result.has_coverage_gap
    assert result.summary_error == "RuntimeError"
    assert summarizer.summarize.await_count == 2
    store.save.assert_called_once()


@pytest.mark.asyncio
async def test_summary_stops_on_non_progressing_update(gap_case, store):
    manager, kwargs, first = gap_case
    store.get.return_value = first
    manager.summarization_service.summarize_until = AsyncMock(return_value=first)
    result = await manager.select(**kwargs)
    assert result.summary == first
    assert result.summary_update_count == 0
    assert result.has_coverage_gap
    assert result.summary_error == "SummaryUpdateNoProgress"
    manager.summarization_service.summarize_until.assert_awaited_once()


@pytest.mark.asyncio
async def test_summary_does_not_repair_when_updates_disabled(gap_case, store, summarizer):
    manager, kwargs, first = gap_case
    store.get.return_value = first
    result = await manager.select(**kwargs, allow_summary_update=False)
    assert result.summary == first
    assert result.has_coverage_gap
    assert result.summary_update_count == 0
    summarizer.summarize.assert_not_awaited()
    store.save.assert_not_called()
