
from dataclasses import dataclass, field
from typing import Any
from uuid import uuid4


@dataclass
class Conversation:
    id: str = field(
        default_factory=lambda: str(uuid4())
    )
    messages: list[dict[str, Any]] = field(
        default_factory=list
    )

    def add_user_message(self, content: str) -> None:
        self.messages.append({
            "role": "user",
            "content": content,
        })

    def add_assistant_message(self, content: Any) -> None:
        self.messages.append({
            "role": "assistant",
            "content": content,
        })

    def add_tool_results(
        self,
        results: list[dict[str, Any]],
    ) -> None:
        self.messages.append({
            "role": "user",
            "content": results,
        })
