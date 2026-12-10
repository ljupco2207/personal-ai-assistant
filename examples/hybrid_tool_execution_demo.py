
"""Live, opt-in tool loop verification using synthetic public arithmetic."""

import argparse
import asyncio
import os
import re
from contextlib import AsyncExitStack
from decimal import Decimal

import httpx

from personal_ai_assistant.capstone.ollama_provider import OllamaProvider
from personal_ai_assistant.capstone.ollama_config import OllamaConfig
from personal_ai_assistant.capstone.logging_config import configure_logging
from personal_ai_assistant.capstone.tool_permissions import (
    ToolPermission,
    ToolPermissionPolicy,
)
from personal_ai_assistant.memory.context_budget import ContextBudget
from personal_ai_assistant.routing import (
    ModelBinding,
    ModelProfile,
    ModelLocation,
    ModelRegistry,
    HybridModelRouter,
    RoutingRequirements,
    PrivacyLevel,
)
from personal_ai_assistant.multi_agent import (
    AgentConfig,
    AgentRole,
    ModelCandidate,
    ModelPricing,
)
from personal_ai_assistant.multi_agent.agent_request import AgentRequest
from personal_ai_assistant.multi_agent.agent_model_policy import AgentModelPolicy
from personal_ai_assistant.multi_agent.hybrid_execution_engine import (
    HybridExecutionEngine,
)
from personal_ai_assistant.orchestration.tool_executor import SharedToolExecutor
from personal_ai_assistant.security.security_gateway import (
    SecurityGateway,
    SecurityContext,
    ToolRule,
    SecurityDenied,
)


class MultiplyBackend:
    def __init__(self):
        self.calls = []

    async def execute(self, name, arguments):
        self.calls.append(arguments)

        result = arguments["a"] * arguments["b"]

        print("TOOL EXECUTED:", arguments, "=>", result)

        return result


async def main(cloud, deny):
    configure_logging()

    async with AsyncExitStack() as stack:
        client = await stack.enter_async_context(
            httpx.AsyncClient(
                timeout=120,
                trust_env=False,
            )
        )

        cfg = OllamaConfig()

        caps = frozenset({
            "text",
            "streaming",
            "structured",
            "tools",
        })

        # Register the local provider.
        bindings = [
            ModelBinding(
                ModelProfile(
                    ModelCandidate(
                        cfg.model,
                        caps,
                        0.5,
                        ModelPricing(
                            Decimal(0),
                            Decimal(0),
                        ),
                    ),
                    ModelLocation.LOCAL,
                    ContextBudget(
                        cfg.context_window,
                        cfg.max_output_tokens,
                        256,
                    ),
                ),
                OllamaProvider(client, cfg),
            )
        ]

        allowed = frozenset()

        # Optionally register the cloud provider.
        if cloud:
            from anthropic import AsyncAnthropic
            from personal_ai_assistant.capstone.anthropic_provider import (
                AnthropicProvider,
            )

            sdk = await stack.enter_async_context(
                AsyncAnthropic(
                    api_key=os.environ["ANTHROPIC_API_KEY"],
                    max_retries=0,
                )
            )

            model = "claude-haiku-4-5"

            bindings.append(
                ModelBinding(
                    ModelProfile(
                        ModelCandidate(
                            model,
                            caps,
                            0.9,
                            ModelPricing(
                                Decimal(1),
                                Decimal(5),
                            ),
                        ),
                        ModelLocation.CLOUD,
                        ContextBudget(
                            32000,
                            1024,
                            256,
                        ),
                    ),
                    AnthropicProvider(sdk, model),
                )
            )

            allowed = frozenset({model})

        # Configure privacy and model requirements.
        privacy = (
            PrivacyLevel.PUBLIC
            if cloud
            else PrivacyLevel.PRIVATE
        )

        policy = AgentModelPolicy(
            RoutingRequirements(
                privacy,
                allowed,
                0.8 if cloud else 0.4,
            )
        )

        # Configure tool permissions.
        permissions = ToolPermissionPolicy({
            "multiply": ToolPermission.AUTO,
        })

        backend = MultiplyBackend()

        executor = SharedToolExecutor(permissions)
        executor.register("multiply", backend)

        # Collect security audit events.
        audit = []

        def record(event):
            audit.append(event)
            print("SECURITY:", event)

        # Configure the security gateway.
        gateway = SecurityGateway(
            executor,
            permissions,
            {
                "multiply": ToolRule(
                    frozenset({"coding"}),
                    lambda a: (
                        set(a) == {"a", "b"}
                        and all(
                            type(v) is int
                            for v in a.values()
                        )
                        and a == {"a": 125, "b": 48}
                    ),
                    lambda a: "math",
                )
            },
            record,
        )

        # Configure the specialized agent.
        config = AgentConfig(
            "coding",
            AgentRole.CODING,
            "hybrid",
            (
                "You are a math assistant. "
                "You must call multiply exactly once "
                "with a=125 and b=48 before answering. "
                "After receiving the tool result, "
                "return only the result as digits."
            ),
        )

        # Define the tool schema.
        tools = [
            {
                "name": "multiply",
                "description": (
                    "Multiply two integers "
                    "and return their product."
                ),
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "a": {
                            "type": "integer",
                        },
                        "b": {
                            "type": "integer",
                        },
                    },
                    "required": ["a", "b"],
                    "additionalProperties": False,
                },
            }
        ]

        # Configure the hybrid execution engine.
        engine = HybridExecutionEngine(
            HybridModelRouter(
                ModelRegistry(bindings)
            ),
            policy,
            config,
            gateway=gateway,
            security_context=SecurityContext(
                "demo-user",
                "coding",
                (
                    frozenset()
                    if deny
                    else frozenset({"math"})
                ),
            ),
            local_tools=tools,
        )

        # Execute the agent request.
        try:
            result = await engine.run_request(
                AgentRequest(
                    "Use multiply to calculate 125 times 48.",
                    privacy=privacy.value,
                )
            )

        except SecurityDenied:
            if (
                not deny
                or backend.calls
                or not audit
                or audit[-1].allowed
                or audit[-1].reason != "resource_denied"
            ):
                raise

            print(
                "PASS: unauthorized execution blocked; "
                "backend calls=0"
            )

            return

        print("FINAL:", result)

        # Validate the final numeric answer.
        #
        # Models may return either:
        #   "6000"
        # or:
        #   "The result of multiplying 125 by 48 is 6000."
        #
        # Both are acceptable for this arithmetic demo.
        answer_numbers = re.findall(
            r"-?\d+(?:\.\d+)?",
            result,
        )

        answer_correct = (
            bool(answer_numbers)
            and Decimal(answer_numbers[-1]) == Decimal(6000)
        )

        # Verify execution, security and answer correctness.
        if (
            deny
            or backend.calls != [{"a": 125, "b": 48}]
            or not answer_correct
            or len(audit) != 1
            or not audit[0].allowed
        ):
            raise SystemExit(
                "FAIL: expected exactly one authorized "
                "tool execution and final answer 6000"
            )

        print(
            "PASS: authorized tool executed exactly once; "
            "final answer verified"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--cloud",
        action="store_true",
        help=(
            "Authorize cloud for synthetic arithmetic; "
            "incurs charges"
        ),
    )

    parser.add_argument(
        "--deny",
        action="store_true",
        help="Remove math resource authorization",
    )

    args = parser.parse_args()

    asyncio.run(
        main(
            args.cloud,
            args.deny,
        )
    )
