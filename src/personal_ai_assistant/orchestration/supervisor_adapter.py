"""Adapt a trusted tool request to the existing Supervisor and SpecializedAgent."""
import json
from dataclasses import asdict, is_dataclass
from personal_ai_assistant.multi_agent import (AgentConfig, AgentRole, AgentRequest, AgentRegistry, AgentDelegator, RuleBasedRouter, SpecializedAgent, Supervisor)
from .workflow_router import ToolRequest
from .tool_executor import SharedToolExecutor

class SupervisorAdapter:
    def __init__(self, executor: SharedToolExecutor):
        self._executor = executor

    async def run(self, request: ToolRequest):
        executor = self._executor
        class Engine:
            async def run(self, user_message, conversation=None):
                # The trusted request is captured, never parsed from model output.
                result = await executor.execute(request.name, request.arguments)
                return json.dumps(asdict(result) if is_dataclass(result) else result)
        registry = AgentRegistry()
        registry.register(SpecializedAgent(Engine(), AgentConfig('tool_agent', AgentRole.RESEARCH, 'deterministic', 'Execute trusted tool request')))
        supervisor = Supervisor(AgentDelegator(registry, RuleBasedRouter()))
        return await supervisor.run((AgentRequest('research tool result'),), eligible_names=frozenset({'tool_agent'}))
