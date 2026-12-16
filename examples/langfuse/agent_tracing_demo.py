"""Run the existing shared-tool workflow using the selected tracing provider."""
import asyncio
from personal_ai_assistant.observability.configuration import selected_provider
from examples.langsmith.agent_tracing_demo import main


if __name__ == "__main__":
    if selected_provider() != "langfuse":
        raise SystemExit("Set OBSERVABILITY_PROVIDER=langfuse")
    from langfuse import get_client
    try:
        asyncio.run(main())
    finally:
        get_client().flush()
