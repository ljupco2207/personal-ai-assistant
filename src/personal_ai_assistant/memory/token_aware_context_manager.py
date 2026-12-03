
from dataclasses import dataclass
from typing import Any

from personal_ai_assistant.memory.token_counter import (
    TokenCounter,
)
from personal_ai_assistant.memory.context_budget import (
    ContextBudget,
)


class ContextBudgetExceededError(Exception):
    """Required input exceeds the available context budget."""


@dataclass(frozen=True)
class ContextSelection:
    messages: list[dict[str, Any]]
    total_history_turns: int
    included_history_turns: int
    fixed_input_tokens: int
    current_turn_tokens: int
    history_tokens: int
    max_input_tokens: int

    @property
    def excluded_history_turns(self) -> int:
        return (
            self.total_history_turns
            - self.included_history_turns
        )

    @property
    def estimated_input_tokens(self) -> int:
        return (
            self.fixed_input_tokens
            + self.current_turn_tokens
            + self.history_tokens
        )

    @property
    def remaining_input_tokens(self) -> int:
        return (
            self.max_input_tokens
            - self.estimated_input_tokens
        )

    @property
    def was_trimmed(self) -> bool:
        return self.excluded_history_turns > 0


class TokenAwareContextManager:

    def __init__(
        self,
        token_counter: TokenCounter,
        budget: ContextBudget,
    ) -> None:
        self.token_counter = token_counter
        self.budget = budget

    def select(
        self,
        history: list[dict[str, Any]],
        current_turn: list[dict[str, Any]],
        system_prompt: str,
        tools: list[dict[str, Any]],
    ) -> ContextSelection:

        if not current_turn:
            raise ValueError(
                "Current turn must not be empty"
            )

        current_turn_groups = self._group_turns(
            current_turn
        )

        if len(current_turn_groups) != 1:
            raise ValueError(
                "Current turn must contain exactly one user turn"
            )

        fixed_input_tokens = (
            self.token_counter.count_text(system_prompt)
            + self.token_counter.count_value(tools)
        )

        current_turn_tokens = (
            self.token_counter.count_messages(current_turn)
        )

        available_tokens = (
            self.budget.available_history_tokens(
                fixed_input_tokens=fixed_input_tokens,
                current_turn_tokens=current_turn_tokens,
            )
        )

        if available_tokens < 0:
            raise ContextBudgetExceededError(
                "Required input exceeds context budget: "
                f"{fixed_input_tokens + current_turn_tokens} "
                "estimated tokens required, "
                f"{self.budget.max_input_tokens} available"
            )

        turns = self._group_turns(history)

        selected_turns: list[
            list[dict[str, Any]]
        ] = []

        history_tokens = 0

        for turn in reversed(turns):

            turn_tokens = (
                self.token_counter.count_messages(turn)
            )

            if turn_tokens > available_tokens:
                break

            selected_turns.append(turn)

            available_tokens -= turn_tokens
            history_tokens += turn_tokens

        selected_turns.reverse()

        selected_messages = [
            message
            for turn in selected_turns
            for message in turn
        ]

        return ContextSelection(
            messages=selected_messages + current_turn,
            total_history_turns=len(turns),
            included_history_turns=len(selected_turns),
            fixed_input_tokens=fixed_input_tokens,
            current_turn_tokens=current_turn_tokens,
            history_tokens=history_tokens,
            max_input_tokens=self.budget.max_input_tokens,
        )

    @staticmethod
    def _group_turns(
        messages: list[dict[str, Any]],
    ) -> list[list[dict[str, Any]]]:

        turns: list[list[dict[str, Any]]] = []

        for message in messages:

            is_user_turn_start = (
                message["role"] == "user"
                and isinstance(message["content"], str)
            )

            if is_user_turn_start:
                turns.append([message])

            elif not turns:
                raise ValueError(
                    "Conversation must begin with a user message"
                )

            else:
                turns[-1].append(message)

        return turns
