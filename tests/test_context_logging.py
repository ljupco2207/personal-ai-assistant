
import json
import logging

from personal_ai_assistant.capstone.logging_config import (
    JsonFormatter,
)


def make_record(**fields):
    record = logging.LogRecord(
        name="personal_ai_assistant.agent",
        level=logging.INFO,
        pathname=__file__,
        lineno=1,
        msg="context_selected",
        args=(),
        exc_info=None,
    )

    for key, value in fields.items():
        setattr(record, key, value)

    return record


class TestContextLogging:

    def test_context_statistics_included(self):
        record = make_record(
            event="context_selected",
            total_history_turns=10,
            included_history_turns=6,
            excluded_history_turns=4,
            estimated_input_tokens=25000,
            remaining_input_tokens=3976,
            was_trimmed=True,
        )

        payload = json.loads(
            JsonFormatter().format(record)
        )

        assert payload["event"] == "context_selected"
        assert payload["total_history_turns"] == 10
        assert payload["included_history_turns"] == 6
        assert payload["excluded_history_turns"] == 4
        assert payload["estimated_input_tokens"] == 25000
        assert payload["remaining_input_tokens"] == 3976
        assert payload["was_trimmed"] is True

    def test_zero_and_false_values_preserved(self):
        record = make_record(
            excluded_history_turns=0,
            was_trimmed=False,
            remaining_input_tokens=0,
        )

        payload = json.loads(
            JsonFormatter().format(record)
        )

        assert payload["excluded_history_turns"] == 0
        assert payload["was_trimmed"] is False
        assert payload["remaining_input_tokens"] == 0

    def test_sensitive_extra_fields_excluded(self):
        record = make_record(
            event="context_selected",
            api_key="fake-secret-key",
            user_message="Private conversation",
            system_prompt="Private instructions",
            tool_result="Sensitive tool data",
        )

        payload = json.loads(
            JsonFormatter().format(record)
        )

        assert "api_key" not in payload
        assert "user_message" not in payload
        assert "system_prompt" not in payload
        assert "tool_result" not in payload

    def test_existing_fields_preserved(self):
        record = make_record(
            event="tool_request_completed",
            run_id="run_123",
            tool_name="search_knowledge",
            duration_ms=419.29,
            step=2,
            error_code="example_error",
        )

        payload = json.loads(
            JsonFormatter().format(record)
        )

        assert payload["event"] == "tool_request_completed"
        assert payload["run_id"] == "run_123"
        assert payload["tool_name"] == "search_knowledge"
        assert payload["duration_ms"] == 419.29
        assert payload["step"] == 2
        assert payload["error_code"] == "example_error"

    def test_missing_context_fields_not_added(self):
        record = make_record(
            event="agent_run_started"
        )

        payload = json.loads(
            JsonFormatter().format(record)
        )

        assert "estimated_input_tokens" not in payload
        assert "was_trimmed" not in payload
