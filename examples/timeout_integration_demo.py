
import asyncio
import os

from pathlib import Path
from time import perf_counter
from typing import Any

from anthropic import AsyncAnthropic
from dotenv import load_dotenv
from pydantic import BaseModel

from personal_ai_assistant.capstone.agent import (
    Agent,
    AgentTimeoutError,
)

from personal_ai_assistant.capstone.approval import (
    ApprovalRequest,
)

from personal_ai_assistant.capstone.tool_registry import (
    Tool,
    ToolRegistry,
)

from personal_ai_assistant.capstone.tool_permissions import (
    ToolPermission,
    ToolPermissionPolicy,
)
from personal_ai_assistant.capstone.logging_config import (
    configure_logging,
)

class EmptyArguments(BaseModel):
    pass


async def fast_tool(
    arguments: EmptyArguments,
) -> dict[str, Any]:

    print("[TOOL] Fast tool started")

    await asyncio.sleep(0.5)

    print("[TOOL] Fast tool completed")

    return {
        "status": "success",
        "message": "Fast operation completed",
    }


async def slow_tool(
    arguments: EmptyArguments,
) -> dict[str, Any]:

    print("[TOOL] Slow tool started")

    try:

        await asyncio.sleep(10)

        return {
            "status": "success",
        }

    finally:

        print("[TOOL] Slow tool cleanup")


async def sensitive_tool(
    arguments: EmptyArguments,
) -> dict[str, Any]:

    print("[TOOL] Sensitive operation executed")

    return {
        "status": "success",
        "message": "Simulated sensitive operation",
    }


# ----------------------------------------
# Simulated approval handler
# ----------------------------------------

class SimulatedApprovalHandler:

    def __init__(
        self,
        delay_seconds: float,
        approved: bool = True,
    ) -> None:

        self.delay_seconds = delay_seconds
        self.approved = approved

    async def approve(
        self,
        request: ApprovalRequest,
    ) -> bool:

        print(
            f"[APPROVAL] Requested: "
            f"{request.tool_name}"
        )

        print(
            f"[APPROVAL] Waiting "
            f"{self.delay_seconds}s"
        )

        try:

            await asyncio.sleep(
                self.delay_seconds
            )

            print(
                f"[APPROVAL] Decision: "
                f"{self.approved}"
            )

            return self.approved

        finally:

            print("[APPROVAL] Cleanup")


# ----------------------------------------
# Registry configuration
# ----------------------------------------

def build_registry() -> ToolRegistry:

    registry = ToolRegistry()

    registry.register(
        Tool(
            name="fast_tool",
            description=(
                "Execute a fast demonstration operation."
            ),
            args_model=EmptyArguments,
            handler=fast_tool,
            parallel_safe=True,
            timeout_seconds=3.0,
        )
    )

    registry.register(
        Tool(
            name="slow_tool",
            description=(
                "Execute a slow demonstration operation."
            ),
            args_model=EmptyArguments,
            handler=slow_tool,
            parallel_safe=True,
            timeout_seconds=2.0,
        )
    )

    registry.register(
        Tool(
            name="sensitive_tool",
            description=(
                "Execute a simulated sensitive operation "
                "that requires approval."
            ),
            args_model=EmptyArguments,
            handler=sensitive_tool,
            parallel_safe=False,
            timeout_seconds=5.0,
        )
    )

    return registry


# ----------------------------------------
# Permission configuration
# ----------------------------------------

def build_permissions() -> ToolPermissionPolicy:

    return ToolPermissionPolicy({
        "fast_tool": ToolPermission.AUTO,
        "slow_tool": ToolPermission.AUTO,
        "sensitive_tool": ToolPermission.APPROVAL,
    })


# ----------------------------------------
# Scenario execution
# ----------------------------------------

async def run_scenario(
    client: AsyncAnthropic,
    title: str,
    prompt: str,
    approval_delay: float = 0.5,
    approval_timeout: float = 3.0,
    run_timeout: float = 60.0,
) -> None:

    print("\n" + "=" * 60)
    print(title)
    print("=" * 60)

    agent = Agent(
        client=client,
        registry=build_registry(),
        permission_policy=build_permissions(),
        approval_handler=SimulatedApprovalHandler(
            delay_seconds=approval_delay,
        ),
        approval_timeout_seconds=approval_timeout,
        run_timeout_seconds=run_timeout,
        max_steps=5,
    )

    started_at = perf_counter()

    try:

        response = await agent.run(prompt)

        print(f"\n[AGENT] {response}")

    except AgentTimeoutError as error:

        print(f"\n[AGENT TIMEOUT] {error}")

    finally:

        elapsed = perf_counter() - started_at

        print(
            f"\n[METRICS] Total duration: "
            f"{elapsed:.2f}s"
        )


# ----------------------------------------
# Main
# ----------------------------------------

async def main() -> None:

    configure_logging()

    project_root = (
        Path(__file__).resolve().parent.parent
    )

    load_dotenv(project_root / ".env")

    api_key = os.getenv("ANTHROPIC_API_KEY")

    if not api_key:

        raise RuntimeError(
            "ANTHROPIC_API_KEY is missing"
        )

    async with AsyncAnthropic(
        api_key=api_key,
    ) as client:

        await run_scenario(
            client=client,
            title="SCENARIO 1: Fast tool",
            prompt=(
                "Call fast_tool exactly once. "
                "Then summarize its result."
            ),
        )

        await run_scenario(
            client=client,
            title="SCENARIO 2: Tool timeout",
            prompt=(
                "Call slow_tool exactly once. "
                "If it fails, do not retry. "
                "Explain the result."
            ),
        )

        await run_scenario(
            client=client,
            title="SCENARIO 3: Successful approval",
            prompt=(
                "Call sensitive_tool exactly once. "
                "Then summarize its result."
            ),
            approval_delay=0.5,
            approval_timeout=3.0,
        )

        await run_scenario(
            client=client,
            title="SCENARIO 4: Approval timeout",
            prompt=(
                "Call sensitive_tool exactly once. "
                "If it fails, do not retry. "
                "Explain the result."
            ),
            approval_delay=10.0,
            approval_timeout=2.0,
        )

        await run_scenario(
            client=client,
            title="SCENARIO 5: Overall Agent timeout",
            prompt=(
                "Call sensitive_tool exactly once."
            ),
            approval_delay=30.0,
            approval_timeout=60.0,
            run_timeout=10.0,
        )


if __name__ == "__main__":

    asyncio.run(main())
