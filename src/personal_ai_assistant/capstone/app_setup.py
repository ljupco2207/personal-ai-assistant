
from pathlib import Path

from anthropic import AsyncAnthropic

from personal_ai_assistant.capstone.agent import Agent
from personal_ai_assistant.capstone.context_manager import (
    ContextManager,
)
from personal_ai_assistant.capstone.console_approval import (
    ConsoleApprovalHandler,
)
from personal_ai_assistant.capstone.tool_setup import (
    build_tool_registry,
)
from personal_ai_assistant.capstone.security_setup import (
    build_permission_policy,
)
from personal_ai_assistant.capstone.rag_setup import (
    build_knowledge_search_tool,
)

def build_agent(
    client: AsyncAnthropic,
    workspace: Path,
    model: str = "claude-haiku-4-5",
    vector_store_path: Path | None = None,
) -> Agent:

    knowledge_search_tool = None

    if vector_store_path is not None:

        knowledge_search_tool = build_knowledge_search_tool(
            workspace=workspace,
            vector_store_path=vector_store_path,
        )

    registry = build_tool_registry(
        workspace=workspace,
        knowledge_search_tool=knowledge_search_tool,
    )

    permission_policy = build_permission_policy()

    context_manager = ContextManager(
        max_turns=10,
    )

    approval_handler = ConsoleApprovalHandler()

    return Agent(
        client=client,
        registry=registry,
        model=model,
        max_steps=10,
        context_manager=context_manager,
        permission_policy=permission_policy,
        approval_handler=approval_handler,
        approval_timeout_seconds=60.0,
        run_timeout_seconds=120.0,
    )
