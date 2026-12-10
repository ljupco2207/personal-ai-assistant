import json
import logging

from datetime import datetime, timezone


class JsonFormatter(logging.Formatter):

    ALLOWED_FIELDS = (
        # General observability
        "event",
        "run_id",
        "tool_name",
        "duration_ms",
        "step",
        "error_code",
        "request_id",
        "http_method",
        "http_route",
        "http_status",
        "provider",
        "model",
        "input_tokens",
        "output_tokens",
        "load_duration_ms",
        "prefill_duration_ms",
        "decode_duration_ms",
        "queue_wait_ms",
        "generation_tokens_per_second",
        "stream_outcome",   

        # Context management
        "total_history_turns",
        "included_history_turns",
        "excluded_history_turns",
        "estimated_input_tokens",
        "remaining_input_tokens",
        "was_trimmed",

        # Conversation summarization
        "summary_used",
        "summary_updated",
        "summary_version",
        "summarized_message_count",
        "summary_update_count",
        "coverage_gap_turns",
        "has_coverage_gap",

        # Long-term memory retrieval
        "memory_count",
        "memory_context_characters",

        # Long-term memory extraction
        "stored_memory_count",

        # Memory lifecycle
        "memory_operation",
        "expired_memory_count",
    )

    def format(
        self,
        record: logging.LogRecord,
    ) -> str:

        payload = {
            "timestamp": datetime.fromtimestamp(
                record.created,
                tz=timezone.utc,
            ).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }

        for field in self.ALLOWED_FIELDS:

            if hasattr(record, field):
                payload[field] = getattr(
                    record,
                    field,
                )

        return json.dumps(
            payload,
            ensure_ascii=True,
        )


def configure_logging(
    level: int = logging.INFO,
) -> None:

    handler = logging.StreamHandler()
    handler.setFormatter(JsonFormatter())

    logger = logging.getLogger(
        "personal_ai_assistant"
    )

    logger.setLevel(level)
    logger.handlers.clear()
    logger.addHandler(handler)
    logger.propagate = False
