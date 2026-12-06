from pathlib import Path
from anthropic import AsyncAnthropic
from personal_ai_assistant.capstone.agent import Agent
from personal_ai_assistant.capstone.console_approval import ConsoleApprovalHandler
from personal_ai_assistant.capstone.tool_setup import build_tool_registry
from personal_ai_assistant.capstone.security_setup import build_permission_policy
from personal_ai_assistant.capstone.rag_setup import build_knowledge_search_tool
from personal_ai_assistant.memory.context_budget import ContextBudget
from personal_ai_assistant.memory.estimated_token_counter import EstimatedTokenCounter
from personal_ai_assistant.memory.token_aware_context_manager import TokenAwareContextManager
from personal_ai_assistant.memory.llm_conversation_summarizer import LLMConversationSummarizer
from personal_ai_assistant.memory.sqlite_summary_store import SQLiteSummaryStore
from personal_ai_assistant.memory.summarization_service import SummarizationService
from personal_ai_assistant.memory.summary_aware_context_manager import SummaryAwareContextManager


from personal_ai_assistant.memory.memory_manager import MemoryManager
from personal_ai_assistant.capstone.tool_registry import ToolRegistry
from personal_ai_assistant.capstone.tool_permissions import ToolPermissionPolicy


def build_agent(
    client: AsyncAnthropic,
    workspace: Path,
    model: str = "claude-haiku-4-5",
    vector_store_path: Path | None = None,
    context_window: int = 32_000,
    max_output_tokens: int = 1_024,
    context_safety_margin: int = 2_000,
    conversation_store_path: Path | None = None,
    user_id: str = "local_user",
    min_excluded_turns: int = 3,
    memory_manager: MemoryManager | None = None,
    memory_retrieval_timeout_seconds: float = 10.0,
    max_summary_updates: int = 3,
    system_prompt: str | None = None,
    max_steps: int = 10,
    run_timeout_seconds: float = 120.0,
    registry: ToolRegistry | None = None,
    permission_policy: ToolPermissionPolicy | None = None,
) -> Agent:
    if not user_id.strip():
        raise ValueError("user_id must not be empty")
    if memory_manager is not None and memory_manager.user_id != user_id:
        raise ValueError("Memory manager user identity mismatch")
    if registry is None:
        if system_prompt is not None:
            raise ValueError("Specialized agents require an explicit tool registry")
        knowledge_search_tool = None
        if vector_store_path is not None:
            knowledge_search_tool = build_knowledge_search_tool(
                workspace=workspace, vector_store_path=vector_store_path,
            )
        registry = build_tool_registry(workspace=workspace, knowledge_search_tool=knowledge_search_tool)
        if permission_policy is None:
            permission_policy = build_permission_policy()
    elif vector_store_path is not None:
        raise ValueError("Configure RAG directly in the explicit registry")
    token_counter = EstimatedTokenCounter(characters_per_token=3.0, message_overhead=4)
    budget = ContextBudget(context_window=context_window, reserved_output_tokens=max_output_tokens,
                           safety_margin=context_safety_margin)
    token_manager = TokenAwareContextManager(token_counter=token_counter, budget=budget)
    summary_manager = None
    if conversation_store_path is not None:
        store = SQLiteSummaryStore(path=conversation_store_path)
        summarizer = LLMConversationSummarizer(client=client, token_counter=token_counter, model=model,
                                              max_output_tokens=1024, max_summary_tokens=1200, max_input_tokens=24000)
        summary_manager = SummaryAwareContextManager(
            context_manager=token_manager,
            summarization_service=SummarizationService(summarizer=summarizer, store=store),
            user_id=user_id, min_excluded_turns=min_excluded_turns, max_summary_updates=max_summary_updates,
        )
    return Agent(client=client, registry=registry, model=model, max_steps=max_steps,
                 token_aware_context_manager=token_manager if summary_manager is None else None,
                 summary_aware_context_manager=summary_manager, max_output_tokens=max_output_tokens,
                 permission_policy=permission_policy, approval_handler=ConsoleApprovalHandler(),
                 approval_timeout_seconds=60.0, run_timeout_seconds=run_timeout_seconds,
                 memory_manager=memory_manager, memory_retrieval_timeout_seconds=memory_retrieval_timeout_seconds,
                 system_prompt=system_prompt)
