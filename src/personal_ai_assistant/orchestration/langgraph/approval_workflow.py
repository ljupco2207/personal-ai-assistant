"""Mock approval workflow; no external side effects or identity verification."""
from typing import TypedDict
from langgraph.graph import START, END, StateGraph
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import interrupt

class ApprovalState(TypedDict, total=False):
    request: str
    approved: bool
    status: str


def build_approval_graph(checkpointer=None):
    def approval(state):
        decision = interrupt({"action": "mock deployment", "request": state["request"]})
        return {"approved": decision is True}

    def execute(state):
        if state.get("approved") is not True:
            raise PermissionError("Approval required")
        return {"status": "completed"}

    def reject(state):
        return {"status": "rejected"}

    builder = StateGraph(ApprovalState)
    builder.add_node("approval", approval)
    builder.add_node("execute", execute)
    builder.add_node("reject", reject)
    builder.add_edge(START, "approval")
    builder.add_conditional_edges("approval", lambda s: "execute" if s["approved"] else "reject", {"execute": "execute", "reject": "reject"})
    builder.add_edge("execute", END)
    builder.add_edge("reject", END)
    return builder.compile(checkpointer=checkpointer if checkpointer is not None else InMemorySaver())
