
from dataclasses import FrozenInstanceError

import pytest

from personal_ai_assistant.capstone.approval import (
    ApprovalRequest,
)


def test_approval_request_preserves_tool_name():
    request = ApprovalRequest.create(
        tool_name="send_email",
        arguments={},
    )

    assert request.tool_name == "send_email"


def test_approval_request_preserves_arguments():
    arguments = {
        "recipient": "john@example.com",
        "subject": "Meeting update",
        "body": "The meeting is cancelled.",
    }

    request = ApprovalRequest.create(
        tool_name="send_email",
        arguments=arguments,
    )

    assert request.arguments == arguments


def test_approval_request_is_independent_of_original_arguments():
    arguments = {
        "recipient": "john@example.com",
    }

    request = ApprovalRequest.create(
        tool_name="send_email",
        arguments=arguments,
    )

    arguments["recipient"] = "sarah@example.com"

    assert request.arguments["recipient"] == "john@example.com"


def test_approval_request_protects_nested_arguments():
    arguments = {
        "recipients": [
            "john@example.com",
        ],
        "metadata": {
            "priority": "normal",
        },
    }

    request = ApprovalRequest.create(
        tool_name="send_email",
        arguments=arguments,
    )

    arguments["recipients"].append("sarah@example.com")
    arguments["metadata"]["priority"] = "high"

    assert request.arguments["recipients"] == [
        "john@example.com",
    ]

    assert request.arguments["metadata"]["priority"] == "normal"


def test_approval_request_returns_independent_arguments():
    request = ApprovalRequest.create(
        tool_name="send_email",
        arguments={
            "recipient": "john@example.com",
        },
    )

    returned_arguments = request.arguments

    returned_arguments["recipient"] = "sarah@example.com"

    assert request.arguments["recipient"] == "john@example.com"


def test_approval_request_is_frozen():
    request = ApprovalRequest.create(
        tool_name="send_email",
        arguments={},
    )

    with pytest.raises(FrozenInstanceError):
        request.tool_name = "delete_all_files"

    with pytest.raises(FrozenInstanceError):
        request.arguments_json = "{}"
