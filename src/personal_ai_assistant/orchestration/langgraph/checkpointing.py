"""Checkpointed mock workflow with injectable failure for recovery tests."""
from typing import TypedDict
from langgraph.graph import START, END, StateGraph
from langgraph.checkpoint.memory import InMemorySaver

class CheckpointState(TypedDict, total=False):
    request: str
    research: str
    result: str

def build_checkpoint_graph(checkpointer=None, *, before_finish=None, on_research=None):
    def research(state):
        if on_research is not None:
            on_research()
        return {"research": f"Requirements: {state['request']}"}

    def finish(state):
        if before_finish is not None:
            before_finish()
        return {"result": f"Completed: {state['research']}"}

    builder = StateGraph(CheckpointState)
    builder.add_node("research", research)
    builder.add_node("finish", finish)
    builder.add_edge(START, "research")
    builder.add_edge("research", "finish")
    builder.add_edge("finish", END)
    return builder.compile(checkpointer=checkpointer if checkpointer is not None else InMemorySaver())

def thread_config(thread_id: str):
    if not isinstance(thread_id, str) or not thread_id.strip():
        raise ValueError("thread_id must be nonempty")
    return {"configurable": {"thread_id": thread_id}}
