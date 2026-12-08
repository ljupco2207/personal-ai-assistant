"""Build standalone graphs without model calls or external side effects."""
from langgraph.graph import END, START, StateGraph

from .workflow_state import ConditionalState, ParallelState, SequentialState


def build_sequential_graph():
    def research(state: SequentialState):
        return {"research": f"Requirements for {state['request']}"}

    def coding(state: SequentialState):
        return {"code": f"Mock implementation: {state['research']}"}

    def review(state: SequentialState):
        return {"review": f"Mock review: {state['code']}"}

    builder = StateGraph(SequentialState)
    for name, node in [("research", research), ("coding", coding), ("review", review)]:
        builder.add_node(name, node)
    builder.add_edge(START, "research")
    builder.add_edge("research", "coding")
    builder.add_edge("coding", "review")
    builder.add_edge("review", END)
    return builder.compile()


def build_conditional_graph():
    def validate(state: ConditionalState):
        for key in ("max_attempts", "pass_on_attempt"):
            value = state[key]
            if type(value) is not int or value < 1:
                raise ValueError(f"{key} must be a positive integer")
        return {"attempts": 0, "approved": False, "status": "running"}

    def coding(state: ConditionalState):
        attempt = state["attempts"] + 1
        return {"attempts": attempt, "code": f"Mock implementation {attempt}: {state['request']}"}

    def review(state: ConditionalState):
        approved = state["attempts"] >= state["pass_on_attempt"]
        status = "approved" if approved else (
            "rejected" if state["attempts"] >= state["max_attempts"] else "running"
        )
        return {"approved": approved, "status": status}

    def route(state: ConditionalState):
        return "retry" if state["status"] == "running" else "finish"

    builder = StateGraph(ConditionalState)
    builder.add_node("validate", validate)
    builder.add_node("coding", coding)
    builder.add_node("review", review)
    builder.add_edge(START, "validate")
    builder.add_edge("validate", "coding")
    builder.add_edge("coding", "review")
    builder.add_conditional_edges("review", route, {"retry": "coding", "finish": END})
    return builder.compile()


def build_parallel_graph():
    def research(state: ParallelState):
        return {"findings": [f"Requirements: {state['request']}"]}

    def security(state: ParallelState):
        return {"findings": ["Authentication needed"]}

    def aggregate(state: ParallelState):
        return {"summary": "; ".join(sorted(state["findings"]))}

    builder = StateGraph(ParallelState)
    builder.add_node("research", research)
    builder.add_node("security", security)
    builder.add_node("aggregate", aggregate)
    builder.add_edge(START, "research")
    builder.add_edge(START, "security")
    builder.add_edge(["research", "security"], "aggregate")
    builder.add_edge("aggregate", END)
    return builder.compile()
