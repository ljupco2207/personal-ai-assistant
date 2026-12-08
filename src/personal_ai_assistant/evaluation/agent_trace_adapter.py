"""Normalize existing Supervisor metadata without inventing missing tool events."""
from typing import Protocol
from .agent_quality import AgentExecutionTrace, AgentStep


class TraceAdapter(Protocol):
    def adapt(self, result) -> AgentExecutionTrace: ...


class SupervisorTraceAdapter:
    def adapt(self, result) -> AgentExecutionTrace:
        steps = tuple(AgentStep(m.sender, 'delegate', m.recipient)
                      for m in result.messages if m.message_type == 'task_request')
        return AgentExecutionTrace(result.workflow_id, steps,
                                   latency_ms=result.duration_ms)
