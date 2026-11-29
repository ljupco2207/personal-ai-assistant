
from unittest.mock import AsyncMock

import pytest

from pydantic import BaseModel

from personal_ai_assistant.capstone.tool_registry import (
    Tool,
)


class EmptyArguments(BaseModel):
    pass


def make_tool(**kwargs) -> Tool:

    return Tool(
        name="test_tool",
        description="Test timeout configuration",
        args_model=EmptyArguments,
        handler=AsyncMock(
            return_value={"success": True}
        ),
        **kwargs,
    )


def test_default_timeout():

    tool = make_tool()

    assert tool.timeout_seconds == 30.0


@pytest.mark.parametrize(
    "timeout",
    [0.1, 1, 5.5, 30.0, 120.0],
)
def test_valid_timeout(timeout):

    tool = make_tool(
        timeout_seconds=timeout
    )

    assert tool.timeout_seconds == timeout


@pytest.mark.parametrize(
    "timeout",
    [
        0,
        -1,
        -10.5,
        float("inf"),
        float("-inf"),
        float("nan"),
        True,
        False,
        None,
        "30",
    ],
)
def test_invalid_timeout(timeout):

    with pytest.raises(
        ValueError,
        match="timeout_seconds must be",
    ):
        make_tool(
            timeout_seconds=timeout
        )


def test_timeout_not_exposed_to_llm():

    tool = make_tool(
        timeout_seconds=15.0
    )

    definition = tool.definition()

    assert "timeout_seconds" not in definition

    assert set(definition) == {
        "name",
        "description",
        "input_schema",
    }
