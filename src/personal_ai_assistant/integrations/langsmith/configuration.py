"""Explicit opt-in for exporting custom orchestration metadata."""
import os


def tracing_enabled() -> bool:
    return all(os.getenv(key, '').strip().lower() == 'true' for key in (
        'ASSISTANT_LANGSMITH_TRACING', 'LANGSMITH_TRACING'
    )) and bool(os.getenv('LANGSMITH_API_KEY', '').strip())
