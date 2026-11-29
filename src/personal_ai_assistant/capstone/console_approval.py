
import asyncio
import json

from personal_ai_assistant.capstone.approval import (
    ApprovalRequest,
)


class ConsoleApprovalHandler:

    def __init__(self) -> None:
        self._lock = asyncio.Lock()

    async def approve(
        self,
        request: ApprovalRequest,
    ) -> bool:

        async with self._lock:
            print("\nApproval required")
            print(f"Tool: {request.tool_name!r}")
            print("Arguments:")

            print(
                json.dumps(
                    request.arguments,
                    indent=2,
                    ensure_ascii=True,
                )
            )

            try:
                answer = await asyncio.to_thread(
                    input,
                    "Approve this action? [y/N]: ",
                )
            except (EOFError, KeyboardInterrupt):
                return False

            approved = answer.strip().lower() in {
                "y",
                "yes",
            }

            if approved:
                print("Action approved.")
            else:
                print("Action rejected.")

            return approved
