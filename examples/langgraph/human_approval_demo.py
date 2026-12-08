from langgraph.types import Command
from personal_ai_assistant.orchestration.langgraph.approval_workflow import build_approval_graph
from personal_ai_assistant.orchestration.langgraph.checkpointing import thread_config

def main():
    graph = build_approval_graph()
    for decision in (True, False):
        config = thread_config(str(decision))
        print("Paused:", graph.invoke({"request": "REST API"}, config))
        print("Resumed:", graph.invoke(Command(resume=decision), config))

if __name__ == "__main__":
    main()
