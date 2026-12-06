from dataclasses import dataclass


@dataclass(frozen=True)
class RoutingDecision:
    agent_name: str
    strategy: str
    reason: str

    def __post_init__(self) -> None:
        for value in (self.agent_name, self.strategy, self.reason):
            if not isinstance(value, str) or not value.strip():
                raise ValueError('Routing fields must be nonblank strings')
