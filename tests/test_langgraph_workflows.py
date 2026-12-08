import pytest

from personal_ai_assistant.orchestration.langgraph import (
    build_conditional_graph,
    build_parallel_graph,
    build_sequential_graph,
)


def test_sequential_workflow():
    result = build_sequential_graph().invoke({"request": "API"})
    assert result["research"] == "Requirements for API"
    assert result["code"] == "Mock implementation: Requirements for API"
    assert result["review"] == "Mock review: Mock implementation: Requirements for API"


@pytest.mark.parametrize("required,limit,attempts,status", [
    (1, 3, 1, "approved"), (3, 3, 3, "approved"), (4, 3, 3, "rejected"),
])
def test_conditional_workflow(required, limit, attempts, status):
    result = build_conditional_graph().invoke({
        "request": "API", "max_attempts": limit, "pass_on_attempt": required,
    })
    assert result["attempts"] == attempts
    assert result["status"] == status
    assert result["approved"] == (status == "approved")


def test_invalid_attempt_limit():
    with pytest.raises(ValueError, match="max_attempts"):
        build_conditional_graph().invoke({
            "request": "API", "max_attempts": 0, "pass_on_attempt": 1,
        })


def test_parallel_reducer_and_join():
    result = build_parallel_graph().invoke({"request": "API", "findings": []})
    assert sorted(result["findings"]) == ["Authentication needed", "Requirements: API"]
    assert result["summary"] == "Authentication needed; Requirements: API"


@pytest.mark.asyncio
async def test_async_invocation():
    result = await build_sequential_graph().ainvoke({"request": "API"})
    assert result["review"].startswith("Mock review:")
