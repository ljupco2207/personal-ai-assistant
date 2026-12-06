import asyncio
from decimal import Decimal as D
import pytest
from personal_ai_assistant.multi_agent.evaluation import *
from personal_ai_assistant.multi_agent.quality_gates import QualityGate
from personal_ai_assistant.multi_agent.observability import *
from personal_ai_assistant.multi_agent.diagnostics import *
from personal_ai_assistant.multi_agent.optimization import *



def test_replay():
    exporter = InMemoryTelemetryExporter(); recorder = ExecutionEventRecorder(exporter)
    event = recorder.record('a','start','task','ok'); recorder.record('b','start','task','ok')
    assert ReplayEngine().replay(exporter.events,'a') == (event,)

