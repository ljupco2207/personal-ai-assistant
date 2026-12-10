from typing import Any, Literal
from pydantic import BaseModel, ConfigDict, Field, model_validator


class ToolCall(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True)
    id: str = Field(min_length=1)
    name: str = Field(min_length=1)
    arguments: dict[str, Any]


class ToolMessage(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True)
    role: Literal['system', 'user', 'assistant', 'tool']
    content: str = ''
    tool_calls: list[ToolCall] = Field(default_factory=list)
    tool_call_id: str | None = None
    tool_name: str | None = None

    @model_validator(mode='after')
    def validate_role(self):
        if self.tool_calls and self.role != 'assistant':
            raise ValueError('Only assistant messages can request tools')
        if self.role == 'tool':
            if not self.tool_call_id or not self.tool_name:
                raise ValueError('Tool result requires call ID and name')
        elif self.tool_call_id is not None or self.tool_name is not None:
            raise ValueError('Tool result fields require tool role')
        return self


class ToolGenerationResponse(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True)
    message: ToolMessage
    model_name: str
    finish_reason: str
