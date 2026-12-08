"""Run the sequential graph with deterministic operations."""
from personal_ai_assistant.orchestration.langgraph import build_sequential_graph


def main():
    print(build_sequential_graph().invoke({"request": "REST API"}))


if __name__ == "__main__":
    main()
