"""Compose a child graph through explicit input/output mapping."""
from typing import TypedDict
from langgraph.graph import START, END, StateGraph

class ResearchState(TypedDict, total=False):
    query: str
    findings: str
    summary: str

class ParentState(TypedDict, total=False):
    request: str
    private_note: str
    research: str
    result: str


def build_research_graph():
    builder = StateGraph(ResearchState)
    builder.add_node("search", lambda s: {"findings": f"Findings: {s['query']}"})
    builder.add_node("summarize", lambda s: {"summary": f"Summary: {s['findings']}"})
    builder.add_edge(START, "search")
    builder.add_edge("search", "summarize")
    builder.add_edge("summarize", END)
    return builder.compile()


def build_hierarchical_graph(child=None):
    child = child if child is not None else build_research_graph()
    def research(state):
        return {"research": child.invoke({"query": state["request"]})["summary"]}
    builder = StateGraph(ParentState)
    builder.add_node("research", research)
    builder.add_node("aggregate", lambda s: {"result": s["research"]})
    builder.add_edge(START, "research")
    builder.add_edge("research", "aggregate")
    builder.add_edge("aggregate", END)
    return builder.compile()
