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

# Request-scoped successful answer-generation models; inherited by child tasks.
from contextlib import contextmanager

_answer_models: ContextVar[list[str] | None] = ContextVar("answer_models", default=None)

@contextmanager
def execution_scope(request_id):
    models = []
    run_token = current_run_id.set(request_id)
    model_token = _answer_models.set(models)
    try:
        yield models
    finally:
        _answer_models.reset(model_token)
        current_run_id.reset(run_token)

def record_answer_model(name):
    models = _answer_models.get()
    if models is not None and name not in models:
        models.append(name)
