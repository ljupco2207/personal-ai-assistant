from pydantic import BaseModel, ConfigDict, Field, field_validator


class ChatRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    message: str = Field(min_length=1, max_length=10000)

    @field_validator("message")
    @classmethod
    def nonblank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Message cannot be blank")
        return value


class ChatResponse(BaseModel):
    answer: str
    model: str


class SessionChatRequest(ChatRequest):
    session_id: str = Field(min_length=1, max_length=64)


class SessionResponse(BaseModel):
    session_id: str


class ApplicationChatRequest(SessionChatRequest):
    mode: str = Field(default='chat', pattern='^(chat|knowledge|agent)$')
    workflow_id: str | None = Field(default=None, min_length=1, max_length=64)

    @field_validator('workflow_id')
    @classmethod
    def valid_workflow(cls, value, info):
        if value is not None and (not value.strip() or info.data.get('mode') != 'agent'):
            raise ValueError('Workflow ID requires agent mode')
        return value
