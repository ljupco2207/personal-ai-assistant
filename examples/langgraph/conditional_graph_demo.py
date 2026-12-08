"""Run the conditional graph with deterministic operations."""
from personal_ai_assistant.orchestration.langgraph import build_conditional_graph


def main():
    print(build_conditional_graph().invoke({"request": "REST API", "max_attempts": 3, "pass_on_attempt": 2}))


if __name__ == "__main__":
    main()
