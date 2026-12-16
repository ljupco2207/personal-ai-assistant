"""Select one external tracing provider; retain legacy opt-in by default."""
import os


def selected_provider() -> str:
    value = os.getenv("OBSERVABILITY_PROVIDER", "langsmith").strip().lower()
    if value not in {"langsmith", "langfuse", "none"}:
        raise ValueError("Invalid OBSERVABILITY_PROVIDER")
    return value
