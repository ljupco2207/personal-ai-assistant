"""Offline suite coordination; no implicit baseline promotion."""
import asyncio
import math
import json
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Awaitable, Callable, Mapping


def number(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError('Invalid metric')
    return value


@dataclass(frozen=True)
class MetricThreshold:
    name: str
    direction: str = 'higher'
    limit: float | None = None
    max_regression: float | None = None
    required: bool = True

    def __post_init__(self):
        if not self.name or self.direction not in ('higher', 'lower'):
            raise ValueError('Invalid threshold')
        if self.limit is not None:
            number(self.limit)
        if self.max_regression is not None and number(self.max_regression) < 0:
            raise ValueError('Negative tolerance')


@dataclass(frozen=True)
class PipelineReport:
    version: str
    metrics: dict[str, float]
    errors: dict[str, str]
    failures: tuple[str, ...]

    @property
    def passed(self):
        return not self.failures and not self.errors

    @property
    def exit_code(self):
        return 0 if self.passed else 1

    def save(self, path):
        Path(path).write_text(json.dumps({**asdict(self), 'passed': self.passed}, indent=2, allow_nan=False))


@dataclass(frozen=True)
class Baseline:
    version: str
    metrics: Mapping[str, float]

    def __post_init__(self):
        if not self.version or not self.metrics:
            raise ValueError('Empty baseline')
        for value in self.metrics.values():
            number(value)

    @classmethod
    def load(cls, path):
        data = json.loads(Path(path).read_text())
        return cls(data['version'], data['metrics'])

    @classmethod
    def promote(cls, report, path):
        if not report.passed:
            raise ValueError('Cannot promote failed report')
        baseline = cls(report.version, dict(report.metrics))
        Path(path).write_text(json.dumps(asdict(baseline), indent=2, allow_nan=False))
        return baseline


Suite = Callable[[], Awaitable[Mapping[str, float | None]]]


class EvaluationPipeline:
    def __init__(self, version: str, suites: Mapping[str, Suite], thresholds: tuple[MetricThreshold, ...], timeout: float = 30):
        if not version or not suites or not thresholds or number(timeout) <= 0:
            raise ValueError('Invalid pipeline configuration')
        if len({t.name for t in thresholds}) != len(thresholds):
            raise ValueError('Duplicate threshold')
        self.version, self.suites, self.thresholds, self.timeout = version, dict(suites), tuple(thresholds), timeout

    async def run(self, baseline: Baseline | None = None):
        metrics, errors, failures = {}, {}, []
        for name, suite in self.suites.items():
            try:
                result = await asyncio.wait_for(suite(), self.timeout)
                if not result:
                    raise ValueError('Empty suite')
                validated = {f'{name}.{key}': number(value) for key, value in result.items() if value is not None}
                metrics.update(validated)
            except Exception:
                errors[name] = 'suite_failed'
        if baseline is not None and baseline.version != self.version:
            failures.append('incompatible_baseline')
        for rule in self.thresholds:
            value = metrics.get(rule.name)
            if value is None:
                if rule.required:
                    failures.append(f'{rule.name}:missing')
                continue
            sign = 1 if rule.direction == 'higher' else -1
            if rule.limit is not None and sign * (value - rule.limit) < 0:
                failures.append(f'{rule.name}:threshold')
            if rule.max_regression is not None:
                old = baseline.metrics.get(rule.name) if baseline else None
                if old is None:
                    failures.append(f'{rule.name}:missing_baseline')
                elif sign * (old - value) > rule.max_regression + 1e-12:
                    failures.append(f'{rule.name}:regression')
        return PipelineReport(self.version, metrics, errors, tuple(failures))
