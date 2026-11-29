import json
from dataclasses import dataclass
from typing import Any, Protocol


@dataclass(frozen=True)
class ApprovalRequest:
    tool_name: str
    arguments_json: str

    @classmethod
    def create(
        cls,
        tool_name: str,
        arguments: dict[str, Any],
    ) -> "ApprovalRequest":
        return cls(
            tool_name=tool_name,
            arguments_json=json.dumps(
                arguments,
                sort_keys=True,
                ensure_ascii=False,
                allow_nan=False,
            ),
        )

    @property
    def arguments(self) -> dict[str, Any]:
        return json.loads(self.arguments_json)

class ApprovalHandler(Protocol):

    async def approve(
        self,
        request: ApprovalRequest,
    ) -> bool:
        ...