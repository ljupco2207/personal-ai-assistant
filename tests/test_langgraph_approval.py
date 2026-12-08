import pytest
from langgraph.types import Command
from personal_ai_assistant.orchestration.langgraph.approval_workflow import build_approval_graph
from personal_ai_assistant.orchestration.langgraph.checkpointing import thread_config

@pytest.mark.parametrize("decision,status", [(True,"completed"),(False,"rejected"),("yes","rejected")])
def test_approval(decision, status):
    graph = build_approval_graph()
    config = thread_config("approval")
    paused = graph.invoke({"request": "API"}, config)
    assert paused["__interrupt__"]
    assert "status" not in paused
    result = graph.invoke(Command(resume=decision), config)
    assert result["status"] == status
    assert result["approved"] is (decision is True)
