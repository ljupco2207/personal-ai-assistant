from personal_ai_assistant.orchestration.langgraph.checkpointing import build_checkpoint_graph, thread_config

def main():
    graph = build_checkpoint_graph()
    config = thread_config("demo")
    print(graph.invoke({"request": "REST API"}, config))
    print("Checkpoint count:", len(list(graph.get_state_history(config))))

if __name__ == "__main__":
    main()
