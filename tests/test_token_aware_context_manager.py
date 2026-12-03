
from copy import deepcopy
from typing import Any

import pytest

from personal_ai_assistant.memory.context_budget import (
    ContextBudget,
)
from personal_ai_assistant.memory.estimated_token_counter import (
    EstimatedTokenCounter,
)
from personal_ai_assistant.memory.token_aware_context_manager import (
    ContextBudgetExceededError,
    TokenAwareContextManager,
)


class FixedTokenCounter:
    """Deterministic token counter for unit tests."""

    def count_text(self, text: str) -> int:
        return len(text)

    def count_value(self, value: Any) -> int:
        return len(value)

    def count_message(
        self,
        message: dict[str, Any],
    ) -> int:
        return message.get("tokens", 10)

    def count_messages(
        self,
        messages: list[dict[str, Any]],
    ) -> int:
        return sum(
            self.count_message(message)
            for message in messages
        )


def make_turn(
    text: str,
    tokens: int = 10,
) -> list[dict[str, Any]]:
    return [
        {
            "role": "user",
            "content": text,
            "tokens": tokens,
        },
        {
            "role": "assistant",
            "content": f"Answer to {text}",
            "tokens": tokens,
        },
    ]


def make_current_turn(
    tokens: int = 10,
) -> list[dict[str, Any]]:
    return [
        {
            "role": "user",
            "content": "Current question",
            "tokens": tokens,
        }
    ]


def make_tool_turn() -> list[dict[str, Any]]:
    return [
        {
            "role": "user",
            "content": "What time is it?",
            "tokens": 10,
        },
        {
            "role": "assistant",
            "content": [
                {
                    "type": "tool_use",
                    "id": "tool_123",
                    "name": "get_current_time",
                    "input": {},
                }
            ],
            "tokens": 10,
        },
        {
            "role": "user",
            "content": [
                {
                    "type": "tool_result",
                    "tool_use_id": "tool_123",
                    "content": "11:18 AM",
                }
            ],
            "tokens": 10,
        },
        {
            "role": "assistant",
            "content": "It is 11:18 AM.",
            "tokens": 10,
        },
    ]


@pytest.fixture
def manager():
    return TokenAwareContextManager(
        token_counter=FixedTokenCounter(),
        budget=ContextBudget(
            context_window=100,
            reserved_output_tokens=10,
            safety_margin=10,
        ),
    )


class TestTokenAwareContextManager:

    def test_empty_history(self, manager):
        current = make_current_turn()

        result = manager.select(
            history=[],
            current_turn=current,
            system_prompt="",
            tools=[],
        )

        assert result.messages == current
        assert result.total_history_turns == 0
        assert result.included_history_turns == 0
        assert not result.was_trimmed

    def test_all_history_fits(self, manager):
        history = (
            make_turn("First")
            + make_turn("Second")
        )
        current = make_current_turn()

        result = manager.select(
            history, current, "", []
        )

        assert result.messages == history + current
        assert result.included_history_turns == 2
        assert not result.was_trimmed

    def test_oldest_turn_removed(self, manager):
        first = make_turn("First", tokens=20)
        second = make_turn("Second", tokens=20)
        current = make_current_turn()

        result = manager.select(
            first + second,
            current,
            "",
            [],
        )

        assert result.messages == second + current
        assert result.excluded_history_turns == 1
        assert result.was_trimmed

    def test_preserves_chronological_order(self, manager):
        first = make_turn("First")
        second = make_turn("Second")
        third = make_turn("Third")

        result = manager.select(
            first + second + third,
            make_current_turn(),
            "",
            [],
        )

        assert result.messages[:6] == (
            first + second + third
        )

    def test_exact_budget_fit(self, manager):
        history = make_turn("First", tokens=35)

        result = manager.select(
            history,
            make_current_turn(),
            "",
            [],
        )

        assert result.remaining_input_tokens == 0
        assert result.included_history_turns == 1

    def test_no_history_budget(self, manager):
        current = make_current_turn(tokens=80)

        result = manager.select(
            make_turn("Old"),
            current,
            "",
            [],
        )

        assert result.messages == current
        assert result.included_history_turns == 0

    def test_current_turn_exceeds_budget(self, manager):
        with pytest.raises(ContextBudgetExceededError):
            manager.select(
                [],
                make_current_turn(tokens=81),
                "",
                [],
            )

    def test_fixed_input_exceeds_budget(self, manager):
        with pytest.raises(ContextBudgetExceededError):
            manager.select(
                [],
                make_current_turn(),
                "x" * 80,
                [],
            )

    def test_system_prompt_reduces_history(self, manager):
        history = make_turn("Old", tokens=30)

        result = manager.select(
            history,
            make_current_turn(),
            "x" * 20,
            [],
        )

        assert result.included_history_turns == 0
        assert result.fixed_input_tokens == 20

    def test_tool_definitions_counted(self, manager):
        result = manager.select(
            [],
            make_current_turn(),
            "abc",
            [{"name": "time"}, {"name": "search"}],
        )

        assert result.fixed_input_tokens == 5

    def test_does_not_skip_large_recent_turn(self, manager):
        old = make_turn("Small", tokens=5)
        recent = make_turn("Large", tokens=40)
        current = make_current_turn()

        result = manager.select(
            old + recent,
            current,
            "",
            [],
        )

        assert result.messages == current
        assert result.excluded_history_turns == 2

    def test_complete_tool_turn_preserved(self, manager):
        tool_turn = make_tool_turn()

        result = manager.select(
            tool_turn,
            make_current_turn(),
            "",
            [],
        )

        assert result.messages[:4] == tool_turn
        assert result.included_history_turns == 1

    def test_tool_turn_removed_as_unit(self, manager):
        tool_turn = make_tool_turn()
        current = make_current_turn(tokens=50)

        result = manager.select(
            tool_turn,
            current,
            "",
            [],
        )

        assert result.messages == current
        assert result.excluded_history_turns == 1

    def test_current_tool_messages_preserved(self, manager):
        current = make_tool_turn()[:-1]

        result = manager.select(
            make_turn("Old"),
            current,
            "",
            [],
        )

        assert result.messages[-3:] == current

    def test_large_current_tool_result(self, manager):
        current = make_tool_turn()[:-1]
        current[-1]["tokens"] = 100

        with pytest.raises(ContextBudgetExceededError):
            manager.select(
                [],
                current,
                "",
                [],
            )

    def test_recalculates_after_tool_execution(self, manager):
        history = (
            make_turn("First")
            + make_turn("Second")
        )

        current = make_current_turn()

        before = manager.select(
            history, current, "", []
        )

        current_with_tools = make_tool_turn()[:-1]
        current_with_tools[-1]["tokens"] = 40

        after = manager.select(
            history,
            current_with_tools,
            "",
            [],
        )

        assert before.included_history_turns == 2
        assert after.included_history_turns == 1

    def test_does_not_modify_history(self, manager):
        history = (
            make_turn("First", tokens=30)
            + make_turn("Second", tokens=30)
        )

        original = deepcopy(history)

        manager.select(
            history,
            make_current_turn(),
            "",
            [],
        )

        assert history == original

    def test_does_not_modify_current_turn(self, manager):
        current = make_tool_turn()[:-1]
        original = deepcopy(current)

        manager.select([], current, "", [])

        assert current == original

    def test_empty_current_turn_rejected(self, manager):
        with pytest.raises(ValueError):
            manager.select([], [], "", [])

    def test_invalid_history_start(self, manager):
        history = [
            {
                "role": "assistant",
                "content": "Orphaned response",
            }
        ]

        with pytest.raises(ValueError):
            manager.select(
                history,
                make_current_turn(),
                "",
                [],
            )

    def test_multiple_current_turns_rejected(self, manager):
        with pytest.raises(ValueError):
            manager.select(
                [],
                make_turn("First")
                + make_turn("Second"),
                "",
                [],
            )

    def test_invalid_current_turn_start(self, manager):
        with pytest.raises(ValueError):
            manager.select(
                [],
                [
                    {
                        "role": "assistant",
                        "content": "Invalid start",
                    }
                ],
                "",
                [],
            )

    def test_context_statistics(self, manager):
        history = (
            make_turn("First", tokens=20)
            + make_turn("Second", tokens=20)
        )

        result = manager.select(
            history,
            make_current_turn(),
            "abcde",
            [],
        )

        assert result.total_history_turns == 2
        assert result.included_history_turns == 1
        assert result.excluded_history_turns == 1
        assert result.fixed_input_tokens == 5
        assert result.current_turn_tokens == 10
        assert result.history_tokens == 40
        assert result.estimated_input_tokens == 55
        assert result.remaining_input_tokens == 25
        assert result.was_trimmed

    def test_real_estimated_token_counter(self):
        manager = TokenAwareContextManager(
            token_counter=EstimatedTokenCounter(),
            budget=ContextBudget(),
        )

        history = [
            {
                "role": "user",
                "content": "My codename is Orion.",
            },
            {
                "role": "assistant",
                "content": "Understood.",
            },
        ]

        current = [
            {
                "role": "user",
                "content": "What is my codename?",
            }
        ]

        result = manager.select(
            history,
            current,
            "You are a helpful assistant.",
            [],
        )

        assert result.messages == history + current
        assert result.estimated_input_tokens > 0
        assert result.remaining_input_tokens > 0
