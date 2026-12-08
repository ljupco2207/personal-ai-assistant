from personal_ai_assistant.orchestration.langgraph.hierarchical_workflow import build_hierarchical_graph, build_research_graph


def test_child_graph():
    assert build_research_graph().invoke({"query": "API"})["summary"] == "Summary: Findings: API"


def test_parent_graph():
    assert build_hierarchical_graph().invoke({"request": "API"})["result"] == "Summary: Findings: API"


def test_explicit_mapping():
    class Child:
        def invoke(self, state):
            assert state == {"query": "API"}
            return {"summary": "safe", "extra": "not exported"}
    result = build_hierarchical_graph(Child()).invoke({"request": "API", "private_note": "private"})
    assert result["result"] == "safe"
    assert "extra" not in result
