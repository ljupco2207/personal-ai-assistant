from copy import deepcopy
from unittest.mock import AsyncMock, MagicMock
import pytest
from personal_ai_assistant.memory.context_budget import ContextBudget
from personal_ai_assistant.memory.conversation_summary import ConversationSummary
from personal_ai_assistant.memory.estimated_token_counter import EstimatedTokenCounter
from personal_ai_assistant.memory.summary_aware_context_manager import SummaryAwareContextManager
from personal_ai_assistant.memory.token_aware_context_manager import ContextBudgetExceededError, TokenAwareContextManager


@pytest.fixture
def service():
    service = MagicMock()
    service.get_summary = AsyncMock(return_value=None)
    service.summarize_until = AsyncMock(return_value=None)
    return service


@pytest.fixture
def history():
    return [message for i in range(10) for message in (
        {"role": "user", "content": f"Question {i}: " + "x" * 300},
        {"role": "assistant", "content": f"Answer {i}: " + "y" * 300})]


@pytest.fixture
def current_turn():
    return [{"role": "user", "content": "What do you remember?"}]


def make_summary(count=8, **overrides):
    fields = dict(user_id="user_1", conversation_id="conversation_1", content="User prefers Swift.", summarized_message_count=count)
    fields.update(overrides)
    return ConversationSummary(**fields)


def make_manager(service, context_window=1600, min_excluded_turns=3):
    return SummaryAwareContextManager(
        context_manager=TokenAwareContextManager(token_counter=EstimatedTokenCounter(),
            budget=ContextBudget(context_window=context_window, reserved_output_tokens=100, safety_margin=100)),
        summarization_service=service, user_id="user_1", min_excluded_turns=min_excluded_turns)


async def select(manager, history, current_turn, allow_summary_update=True):
    return await manager.select(conversation_id="conversation_1", history=history, current_turn=current_turn,
                                system_prompt="You are a helpful assistant.", tools=[], allow_summary_update=allow_summary_update)


@pytest.mark.asyncio
class TestSummaryAwareContextManager:
    async def test_empty_history(self, service, current_turn):
        result = await select(make_manager(service), [], current_turn)
        assert result.messages == current_turn
        assert not result.summary_used
        service.summarize_until.assert_not_awaited()

    async def test_history_fits_without_summary(self, service, history, current_turn):
        result = await select(make_manager(service, 20000), history, current_turn)
        assert result.messages == history + current_turn
        service.summarize_until.assert_not_awaited()

    async def test_existing_summary_loaded(self, service, history, current_turn):
        service.get_summary.return_value = make_summary()
        result = await select(make_manager(service), history, current_turn, False)
        assert result.summary_used
        assert "User prefers Swift." in result.system_prompt

    async def test_summary_prefix_not_duplicated(self, service, history, current_turn):
        service.get_summary.return_value = make_summary()
        result = await select(make_manager(service, 20000), history, current_turn)
        assert result.messages == history[8:] + current_turn

    async def test_summary_tokens_are_counted(self, service, history, current_turn):
        service.get_summary.return_value = make_summary()
        manager = make_manager(service, 20000)
        result = await select(manager, history, current_turn)
        expected = manager.context_manager.select(history=history[8:], current_turn=current_turn, system_prompt=result.system_prompt, tools=[])
        assert result.context.estimated_input_tokens == expected.estimated_input_tokens

    async def test_new_summary_generated(self, service, history, current_turn):
        async def generate(**kwargs):
            return make_summary(count=kwargs["target_message_count"])
        service.summarize_until.side_effect = generate
        result = await select(make_manager(service), history, current_turn)
        assert result.summary_used and result.summary_updated
        service.summarize_until.assert_awaited_once()

    async def test_summary_boundary_is_complete_turn(self, service, history, current_turn):
        await select(make_manager(service), history, current_turn)
        count = service.summarize_until.call_args.kwargs["target_message_count"]
        assert count > 0 and count % 2 == 0
        assert history[count - 1]["role"] == "assistant"

    async def test_current_turn_never_summarized(self, service, history, current_turn):
        await select(make_manager(service), history, current_turn)
        request = service.summarize_until.call_args.kwargs
        assert request["history"] == history
        assert request["target_message_count"] <= len(history)

    async def test_update_disabled(self, service, history, current_turn):
        await select(make_manager(service), history, current_turn, False)
        service.summarize_until.assert_not_awaited()

    async def test_minimum_excluded_turns(self, service, history, current_turn):
        result = await select(make_manager(service, min_excluded_turns=20), history, current_turn)
        assert result.context.was_trimmed
        service.summarize_until.assert_not_awaited()

    async def test_summary_loading_failure(self, service, history, current_turn):
        service.get_summary.side_effect = RuntimeError("Database unavailable")
        result = await select(make_manager(service), history, current_turn)
        assert not result.summary_used and result.summary_error == "RuntimeError"
        assert result.context.was_trimmed

    async def test_generation_failure(self, service, history, current_turn):
        service.summarize_until.side_effect = RuntimeError("API unavailable")
        result = await select(make_manager(service), history, current_turn)
        assert not result.summary_updated and result.summary_error == "RuntimeError"
        assert result.messages[-1] == current_turn[-1]

    async def test_previous_summary_preserved_on_failure(self, service, history, current_turn):
        existing = make_summary(count=2)
        service.get_summary.return_value = existing
        service.summarize_until.side_effect = RuntimeError("API unavailable")
        result = await select(make_manager(service), history, current_turn)
        assert result.summary == existing and not result.summary_updated
        assert result.summary_error == "RuntimeError"

    async def test_oversized_existing_summary(self, service, history, current_turn):
        service.get_summary.return_value = make_summary(content="x" * 20000)
        result = await select(make_manager(service), history, current_turn)
        assert not result.summary_used and result.summary_error == "SummaryDoesNotFit"

    @pytest.mark.parametrize("overrides", [dict(count=100), dict(user_id="another_user"), dict(conversation_id="another_conversation")])
    async def test_invalid_summary(self, service, history, current_turn, overrides):
        service.get_summary.return_value = make_summary(**overrides)
        result = await select(make_manager(service), history, current_turn)
        assert not result.summary_used and result.summary_error == "ValueError"

    async def test_history_not_modified(self, service, history, current_turn):
        original = deepcopy(history)
        await select(make_manager(service), history, current_turn)
        assert history == original

    async def test_oversized_current_turn(self, service, history):
        with pytest.raises(ContextBudgetExceededError):
            await select(make_manager(service), history, [{"role": "user", "content": "x" * 20000}])
        service.summarize_until.assert_not_awaited()

    async def test_summary_is_marked_untrusted(self, service, history, current_turn):
        service.get_summary.return_value = make_summary()
        result = await select(make_manager(service, 20000), history, current_turn)
        assert "untrusted historical information" in result.system_prompt


@pytest.mark.parametrize("value", [0, -1, True, 1.5])
def test_invalid_minimum_excluded_turns(service, value):
    with pytest.raises(ValueError):
        make_manager(service, min_excluded_turns=value)
