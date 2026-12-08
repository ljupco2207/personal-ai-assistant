from personal_ai_assistant.orchestration.langgraph.hierarchical_workflow import build_hierarchical_graph

def main():
    print(build_hierarchical_graph().invoke({"request": "REST API"}))

if __name__ == "__main__":
    main()
