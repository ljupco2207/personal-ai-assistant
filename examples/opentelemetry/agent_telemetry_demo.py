"""Instrument the existing shared-tool workflow with local console telemetry."""
import asyncio
import os
from examples.langsmith.agent_tracing_demo import main
from personal_ai_assistant.observability.telemetry import console_telemetry

if __name__ == '__main__':
    if os.getenv('OTEL_ASSISTANT_ENABLED', 'false').lower() != 'true':
        raise SystemExit('Set OTEL_ASSISTANT_ENABLED=true')
    with console_telemetry():
        asyncio.run(main())
