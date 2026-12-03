
import pytest
from pydantic import BaseModel

from personal_ai_assistant.memory.estimated_token_counter import (
    EstimatedTokenCounter,
)
from personal_ai_assistant.memory.context_budget import (
    ContextBudget,
)


class TextBlock(BaseModel):
    type: str = "text"
    text: str


class TestEstimatedTokenCounter:

    def test_empty_text(self):
        counter = EstimatedTokenCounter()

        assert counter.count_text("") == 0

    def test_short_text(self):
        counter = EstimatedTokenCounter()

        assert counter.count_text("Hello") == 2

    def test_rounds_up(self):
        counter = EstimatedTokenCounter()

        assert counter.count_text("abcd") == 2

    def test_custom_ratio(self):
        counter = EstimatedTokenCounter(
            characters_per_token=4.0,
        )

        assert counter.count_text("abcdefgh") == 2

    def test_unicode_text(self):
        counter = EstimatedTokenCounter()

        assert counter.count_text("Здраво") == 4

    def test_emoji(self):
        counter = EstimatedTokenCounter()

        assert counter.count_text("🚀") == 2

    @pytest.mark.parametrize(
        "ratio",
        [0, -1, float("nan"), float("inf")],
    )
    def test_invalid_ratio(self, ratio):
        with pytest.raises(ValueError):
            EstimatedTokenCounter(
                characters_per_token=ratio,
            )

    def test_invalid_overhead(self):
        with pytest.raises(ValueError):
            EstimatedTokenCounter(
                message_overhead=-1,
            )

    def test_message_overhead(self):
        counter = EstimatedTokenCounter(
            message_overhead=4,
        )

        message = {
            "role": "user",
            "content": "Hello",
        }

        assert counter.count_message(message) == (
            counter.count_value(message) + 4
        )

    def test_empty_messages(self):
        counter = EstimatedTokenCounter()

        assert counter.count_messages([]) == 0

    def test_multiple_messages(self):
        counter = EstimatedTokenCounter()

        messages = [
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi"},
        ]

        expected = sum(
            counter.count_message(message)
            for message in messages
        )

        assert counter.count_messages(messages) == expected

    def test_structured_tool_use(self):
        counter = EstimatedTokenCounter()

        message = {
            "role": "assistant",
            "content": [
                {
                    "type": "tool_use",
                    "id": "tool_123",
                    "name": "get_current_time",
                    "input": {},
                }
            ],
        }

        assert counter.count_message(message) > 0

    def test_tool_result_size(self):
        counter = EstimatedTokenCounter()

        small = {
            "role": "user",
            "content": [
                {
                    "type": "tool_result",
                    "tool_use_id": "tool_123",
                    "content": "short result",
                }
            ],
        }

        large = {
            "role": "user",
            "content": [
                {
                    "type": "tool_result",
                    "tool_use_id": "tool_123",
                    "content": "x" * 10_000,
                }
            ],
        }

        assert (
            counter.count_message(large)
            > counter.count_message(small)
        )

    def test_pydantic_content_block(self):
        counter = EstimatedTokenCounter()

        block = TextBlock(text="Hello")

        message = {
            "role": "assistant",
            "content": [block],
        }

        equivalent = {
            "role": "assistant",
            "content": [block.model_dump()],
        }

        assert (
            counter.count_message(message)
            == counter.count_message(equivalent)
        )

    def test_tool_definitions(self):
        counter = EstimatedTokenCounter()

        tools = [
            {
                "name": "get_current_time",
                "description": "Return the current time",
                "input_schema": {
                    "type": "object",
                    "properties": {},
                },
            }
        ]

        assert counter.count_value(tools) > 0

    def test_unsupported_value(self):
        counter = EstimatedTokenCounter()

        with pytest.raises(TypeError):
            counter.count_value(object())

    def test_non_finite_json_value(self):
        counter = EstimatedTokenCounter()

        with pytest.raises(ValueError):
            counter.count_value(float("nan"))


class TestContextBudget:

    def test_default_budget(self):
        budget = ContextBudget()

        assert budget.context_window == 32_000
        assert budget.reserved_output_tokens == 1_024
        assert budget.safety_margin == 2_000

    def test_max_input_tokens(self):
        budget = ContextBudget()

        assert budget.max_input_tokens == 28_976

    def test_custom_budget(self):
        budget = ContextBudget(
            context_window=10_000,
            reserved_output_tokens=1_000,
            safety_margin=500,
        )

        assert budget.max_input_tokens == 8_500

    def test_available_history(self):
        budget = ContextBudget(
            context_window=10_000,
            reserved_output_tokens=1_000,
            safety_margin=500,
        )

        assert budget.available_history_tokens(
            fixed_input_tokens=2_000,
            current_turn_tokens=1_500,
        ) == 5_000

    def test_zero_available_history(self):
        budget = ContextBudget(
            context_window=1_000,
            reserved_output_tokens=100,
            safety_margin=100,
        )

        assert budget.available_history_tokens(
            fixed_input_tokens=300,
            current_turn_tokens=500,
        ) == 0

    def test_negative_available_history(self):
        budget = ContextBudget(
            context_window=1_000,
            reserved_output_tokens=100,
            safety_margin=100,
        )

        assert budget.available_history_tokens(
            fixed_input_tokens=300,
            current_turn_tokens=600,
        ) == -100

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"context_window": 0},
            {"context_window": -1},
            {"reserved_output_tokens": 0},
            {"reserved_output_tokens": -1},
            {"safety_margin": -1},
            {
                "context_window": 100,
                "reserved_output_tokens": 50,
                "safety_margin": 50,
            },
        ],
    )
    def test_invalid_budget(self, kwargs):
        with pytest.raises(ValueError):
            ContextBudget(**kwargs)

    def test_negative_fixed_tokens(self):
        budget = ContextBudget()

        with pytest.raises(ValueError):
            budget.available_history_tokens(
                fixed_input_tokens=-1,
                current_turn_tokens=100,
            )

    def test_negative_current_turn_tokens(self):
        budget = ContextBudget()

        with pytest.raises(ValueError):
            budget.available_history_tokens(
                fixed_input_tokens=100,
                current_turn_tokens=-1,
            )
