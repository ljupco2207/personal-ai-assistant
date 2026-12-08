"""Run the parallel graph with deterministic operations."""
from personal_ai_assistant.orchestration.langgraph import build_parallel_graph


def main():
    print(build_parallel_graph().invoke({"request": "REST API", "findings": []}))


if __name__ == "__main__":
    main()
