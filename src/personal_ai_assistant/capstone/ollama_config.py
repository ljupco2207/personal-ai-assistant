from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from urllib.parse import urlsplit


class OllamaConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra='forbid', strict=True, allow_inf_nan=False)
    model: str = 'llama3.1:8b'
    base_url: str = 'http://localhost:11434'
    context_window: int = Field(default=4096, gt=0)
    max_output_tokens: int = Field(default=512, gt=0)
    temperature: float = Field(default=0.2, ge=0, le=2)
    keep_alive: str = '5m'
    max_concurrency: int = Field(default=1, gt=0)
    max_waiting: int = Field(default=8, ge=0)
    queue_timeout: float = Field(default=30.0, gt=0)
    generation_timeout: float = Field(default=120.0, gt=0)

    @field_validator('model', 'keep_alive')
    @classmethod
    def nonblank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError('Value must not be blank')
        return value

    @field_validator('base_url')
    @classmethod
    def validate_url(cls, value: str) -> str:
        url = urlsplit(value)
        if (url.scheme not in ('http', 'https') or not url.hostname or url.username
                or url.password or url.query or url.fragment or url.path not in ('', '/')):
            raise ValueError('Expected a trusted HTTP(S) server origin')
        return value.rstrip('/')

    @model_validator(mode='after')
    def validate_budget(self):
        if self.max_output_tokens >= self.context_window:
            raise ValueError('Output budget must be smaller than context window')
        return self
