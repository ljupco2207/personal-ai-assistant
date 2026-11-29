import logging

from contextvars import ContextVar
from typing import Any


logger = logging.getLogger(
    "personal_ai_assistant.agent"
)

current_run_id: ContextVar[str | None] = ContextVar(
    "current_run_id",
    default=None,
)


def log_event(
    event: str,
    level: int = logging.INFO,
    **fields: Any,
) -> None:
    logger.log(
        level,
        event,
        extra={
            **fields,
            "event": event,
            "run_id": current_run_id.get(),
        },
    )