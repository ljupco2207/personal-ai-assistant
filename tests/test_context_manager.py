
import pytest

from personal_ai_assistant.capstone.context_manager import (
    ContextManager,
)


def test_keeps_recent_turns():
    messages = [
        {"role": "user", "content": "Turn 1"},
        {"role": "assistant", "content": "Answer 1"},
        {"role": "user", "content": "Turn 2"},
        {"role": "assistant", "content": "Answer 2"},
        {"role": "user", "content": "Turn 3"},
        {"role": "assistant", "content": "Answer 3"},
    ]

    manager = ContextManager(max_turns=2)

    result = manager.trim(messages)

    assert len(result) == 4
    assert result[0]["content"] == "Turn 2"


def test_preserves_tool_exchange():
    messages = [
        {"role": "user", "content": "Old question"},
        {"role": "assistant", "content": "Old answer"},
        {"role": "user", "content": "What time is it?"},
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
        },
        {
            "role": "user",
            "content": [
                {
                    "type": "tool_result",
                    "tool_use_id": "tool_123",
                    "content": '{"time": "16:30"}',
                }
            ],
        },
        {
            "role": "assistant",
            "content": "It's 4:30 PM.",
        },
    ]

    manager = ContextManager(max_turns=1)

    result = manager.trim(messages)

    assert len(result) == 4
    assert result[0]["content"] == "What time is it?"
    assert result[1]["content"][0]["type"] == "tool_use"
    assert result[2]["content"][0]["type"] == "tool_result"


def test_rejects_invalid_max_turns():
    with pytest.raises(ValueError):
        ContextManager(max_turns=0)
