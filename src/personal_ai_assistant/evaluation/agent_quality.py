"""Offline evaluation of trusted, observable agent execution records."""
from collections import Counter
from dataclasses import dataclass
from enum import StrEnum
from math import isfinite
from typing import Mapping
from types import MappingProxyType
import json
from .evaluation_core import EvaluationResult


class MatchMode(StrEnum):
    EXACT = 'exact'
    ORDERED = 'ordered'
    UNORDERED = 'unordered'


def matches(actual, expected, mode):
    actual, expected = tuple(actual), tuple(expected)
    if mode == MatchMode.EXACT:
        return actual == expected
    if mode == MatchMode.UNORDERED:
        return not (Counter(expected) - Counter(actual))
    if mode == MatchMode.ORDERED:
        remaining = iter(actual)
        return all(any(item == wanted for item in remaining) for wanted in expected)
    raise ValueError('Invalid match mode')


def nonnegative(value):
    if type(value) not in (int, float) or not isfinite(value) or value < 0:
        raise ValueError('Expected finite nonnegative number')


def canonical(arguments):
    return json.dumps(dict(arguments), sort_keys=True, allow_nan=False)


@dataclass(frozen=True)
class AgentStep:
    agent: str
    action: str
    target: str
    success: bool | None = None
    arguments_json: str | None = None

    def __post_init__(self):
        if not all(isinstance(x, str) and x.strip() for x in (self.agent, self.action, self.target)):
            raise ValueError('Invalid step')
        if self.success is not None and type(self.success) is not bool:
            raise ValueError('Invalid success flag')
        if self.arguments_json is not None:
            value = json.loads(self.arguments_json)
            if not isinstance(value, dict):
                raise ValueError('Expected argument object')
            object.__setattr__(self, 'arguments_json', canonical(value))


@dataclass(frozen=True)
class AgentExecutionTrace:
    task_id: str
    steps: tuple[AgentStep, ...]
    outcome_success: bool | None = None
    latency_ms: float | None = None
    cost_usd: float | None = None
    tools_complete: bool = False
    trajectory_complete: bool = False
    policy_violations: tuple[str, ...] = ()

    def __post_init__(self):
        if not isinstance(self.task_id, str) or not self.task_id.strip():
            raise ValueError('Invalid task ID')
        object.__setattr__(self, 'steps', tuple(self.steps))
        object.__setattr__(self, 'policy_violations', tuple(self.policy_violations))
        if not all(isinstance(s, AgentStep) for s in self.steps):
            raise ValueError('Invalid steps')
        for flag in (self.tools_complete, self.trajectory_complete):
            if type(flag) is not bool:
                raise ValueError('Invalid coverage flag')
        if self.outcome_success is not None and type(self.outcome_success) is not bool:
            raise ValueError('Invalid outcome')
        for value in (self.latency_ms, self.cost_usd):
            if value is not None:
                nonnegative(value)


@dataclass(frozen=True)
class AgentExpectations:
    required_tools: tuple[str, ...] = ()
    allowed_tools: frozenset[str] | None = None
    expected_agents: tuple[str, ...] = ()
    expected_trajectory: tuple[str, ...] | None = None
    match_mode: MatchMode = MatchMode.ORDERED
    expected_arguments: tuple[tuple[str, str], ...] = ()
    max_steps: int | None = None
    max_latency_ms: float | None = None
    max_cost_usd: float | None = None
    require_success: bool = True

    def __post_init__(self):
        if self.max_steps is not None and (type(self.max_steps) is not int or self.max_steps < 0):
            raise ValueError('Invalid step limit')
        for value in (self.max_latency_ms, self.max_cost_usd):
            if value is not None:
                nonnegative(value)
        if not isinstance(self.match_mode, MatchMode) or type(self.require_success) is not bool:
            raise ValueError('Invalid policy')


@dataclass(frozen=True)
class AgentQualityReport:
    checks: Mapping[str, bool]

    @property
    def failures(self):
        return tuple(name for name, passed in self.checks.items() if not passed)

    @property
    def passed(self):
        return not self.failures

    @property
    def score(self):
        return sum(self.checks.values()) / len(self.checks)


class AgentQualityEvaluator:
    name = 'agent_quality'

    def __init__(self, expectations_by_case: Mapping[str, AgentExpectations]):
        self.expectations = dict(expectations_by_case)

    def assess(self, case, trace: AgentExecutionTrace):
        e = self.expectations[case.id]
        tools = tuple(s for s in trace.steps if s.action == 'tool_call')
        checks = {'recorded_policy_violations': not trace.policy_violations}
        if e.require_success:
            checks['outcome'] = trace.outcome_success is True
        if e.required_tools:
            checks['required_tools'] = matches((s.target for s in tools if s.success is True), e.required_tools, MatchMode.UNORDERED)
        if e.allowed_tools is not None:
            checks['allowed_tools'] = trace.tools_complete and all(s.target in e.allowed_tools for s in tools)
        if e.expected_agents:
            checks['delegation'] = matches((s.target for s in trace.steps if s.action == 'delegate'), e.expected_agents, MatchMode.UNORDERED)
        if e.expected_trajectory is not None:
            checks['trajectory'] = trace.trajectory_complete and matches((s.target for s in trace.steps), e.expected_trajectory, e.match_mode)
        if e.expected_arguments:
            actual = Counter((s.target, s.arguments_json) for s in tools if s.success is True)
            expected = Counter((name, canonical(json.loads(raw))) for name, raw in e.expected_arguments)
            checks['arguments'] = not (expected - actual)
        if e.max_steps is not None:
            checks['steps'] = trace.trajectory_complete and len(trace.steps) <= e.max_steps
        for name, value, limit in (('latency', trace.latency_ms, e.max_latency_ms), ('cost', trace.cost_usd, e.max_cost_usd)):
            if limit is not None:
                checks[name] = value is not None and value <= limit
        return AgentQualityReport(MappingProxyType(checks))

    async def evaluate(self, case, output):
        report = self.assess(case, output)
        return EvaluationResult(self.name, report.score, 'Failed checks: ' + ', '.join(report.failures), report.passed)
