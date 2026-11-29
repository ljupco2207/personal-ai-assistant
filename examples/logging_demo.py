import logging

from personal_ai_assistant.capstone.logging_config import (
    configure_logging,
)


configure_logging()

logger = logging.getLogger(
    "personal_ai_assistant.demo"
)

logger.info(
    "Tool execution completed",
    extra={
        "event": "tool_completed",
        "run_id": "run_001",
        "tool_name": "read_file",
        "duration_ms": 120,
    },
)

logger.warning(
    "Tool execution timed out",
    extra={
        "event": "tool_timeout",
        "run_id": "run_001",
        "tool_name": "slow_tool",
        "duration_ms": 2000,
        "error_code": "TOOL_TIMEOUT",
    },
)