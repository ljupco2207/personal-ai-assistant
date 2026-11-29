import hashlib
import json

from typing import Any


def create_operation_fingerprint(
    tool_name: str,
    arguments: dict[str, Any],
) -> str:

    payload = {
        "tool_name": tool_name,
        "arguments": arguments,
    }

    canonical_payload = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )

    return hashlib.sha256(
        canonical_payload.encode("utf-8")
    ).hexdigest()