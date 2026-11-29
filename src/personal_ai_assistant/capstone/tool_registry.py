import math
import asyncio
from dataclasses import dataclass
from typing import Any, Awaitable, Callable

from pydantic import BaseModel, ValidationError

from personal_ai_assistant.capstone.tool_errors import (
    ToolExecutionError,
    ToolNotFoundError,
    ToolValidationError,
    ToolTimeoutError
)


ToolHandler = Callable[
    [BaseModel],
    Awaitable[dict[str, Any]],
]



@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    args_model: type[BaseModel]
    handler: ToolHandler

    deduplicate: bool = False
    parallel_safe: bool = False

    timeout_seconds: float = 30.0

    def __post_init__(self) -> None:

        if (
            isinstance(self.timeout_seconds, bool)
            or not isinstance(
                self.timeout_seconds,
                (int, float),
            )
            or not math.isfinite(self.timeout_seconds)
            or self.timeout_seconds <= 0
        ):
            raise ValueError(
                "timeout_seconds must be a positive "
                "finite number"
            )

    def definition(self) -> dict[str, Any]:

        return {
            "name": self.name,
            "description": self.description,
            "input_schema": (
                self.args_model.model_json_schema()
            ),
        }


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

    def register(self, tool: Tool) -> None:
        if tool.name in self._tools:
            raise ValueError(
                f"Tool already registered: {tool.name}"
            )

        self._tools[tool.name] = tool

    def get_definitions(self) -> list[dict[str, Any]]:
        return [
            tool.definition()
            for tool in self._tools.values()
        ]

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name)

    def _get_required_tool(self, name: str) -> Tool:
        tool = self.get(name)

        if tool is None:
            raise ToolNotFoundError(
                f"Unknown tool: {name}"
            )

        return tool

    def validate_arguments(
        self,
        name: str,
        arguments: dict[str, Any],
    ) -> BaseModel:
        tool = self._get_required_tool(name)

        try:
            return tool.args_model.model_validate(
                arguments
            )
        except ValidationError as error:
            raise ToolValidationError(
                f"Invalid arguments for tool '{name}'"
            ) from error

    
    async def execute_validated(
        self,
        name: str,
        validated_args: BaseModel,
    ) -> dict[str, Any]:

        tool = self._get_required_tool(name)

        if type(validated_args) is not tool.args_model:
            raise ToolValidationError(
                f"Invalid argument model for tool '{name}'"
            )

        deadline = asyncio.timeout(
            tool.timeout_seconds
        )

        try:
            async with deadline:

                result = await tool.handler(
                    validated_args
                )

        except TimeoutError as error:

            if deadline.expired():
                raise ToolTimeoutError(
                    f"Tool '{name}' exceeded its "
                    f"{tool.timeout_seconds}s execution timeout"
                ) from error

            raise ToolExecutionError(
                f"Tool '{name}' execution failed"
            ) from error

        except Exception as error:

            raise ToolExecutionError(
                f"Tool '{name}' execution failed"
            ) from error

        if deadline.expired():
            raise ToolTimeoutError(
                f"Tool '{name}' exceeded its "
                f"{tool.timeout_seconds}s execution timeout"
            )

        return result


    async def execute(
        self,
        name: str,
        arguments: dict[str, Any],
    ) -> dict[str, Any]:
        validated_args = self.validate_arguments(
            name,
            arguments,
        )

        return await self.execute_validated(
            name,
            validated_args,
        )
