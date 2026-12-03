
from dataclasses import dataclass


@dataclass(frozen=True)
class ContextBudget:
    """
    Application-level context budget.

    Includes input tokens, reserved output tokens
    and a safety margin.
    """

    context_window: int = 32_000
    reserved_output_tokens: int = 1_024
    safety_margin: int = 2_000

    def __post_init__(self) -> None:
        if self.context_window <= 0:
            raise ValueError(
                "context_window must be positive"
            )

        if self.reserved_output_tokens <= 0:
            raise ValueError(
                "reserved_output_tokens must be positive"
            )

        if self.safety_margin < 0:
            raise ValueError(
                "safety_margin must not be negative"
            )

        if self.max_input_tokens <= 0:
            raise ValueError(
                "Context budget leaves no room for input"
            )

    @property
    def max_input_tokens(self) -> int:
        return (
            self.context_window
            - self.reserved_output_tokens
            - self.safety_margin
        )

    def available_history_tokens(
        self,
        fixed_input_tokens: int,
        current_turn_tokens: int,
    ) -> int:
        if fixed_input_tokens < 0:
            raise ValueError(
                "fixed_input_tokens must not be negative"
            )

        if current_turn_tokens < 0:
            raise ValueError(
                "current_turn_tokens must not be negative"
            )

        return (
            self.max_input_tokens
            - fixed_input_tokens
            - current_turn_tokens
        )
