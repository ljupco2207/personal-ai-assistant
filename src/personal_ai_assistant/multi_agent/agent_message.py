import json
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from types import MappingProxyType
from collections.abc import Mapping
from uuid import uuid4

from .message_type import MessageType
from .agent_request import AgentRequest
from .agent_result import AgentResult


def _freeze(value):
    if isinstance(value, Mapping):
        if any(not isinstance(k, str) for k in value):
            raise ValueError('Payload keys must be strings')
        return MappingProxyType({k: _freeze(v) for k, v in value.items()})
    if isinstance(value, (list, tuple)):
        return tuple(_freeze(v) for v in value)
    if value is None or type(value) in (str, int, float, bool):
        return value
    raise ValueError('Payload must contain JSON values')


def _thaw(value):
    if isinstance(value, Mapping):
        return {k: _thaw(v) for k, v in value.items()}
    if isinstance(value, tuple):
        return [_thaw(v) for v in value]
    return value


@dataclass(frozen=True)
class AgentMessage:
    workflow_id: str
    correlation_id: str
    sender: str
    recipient: str
    message_type: MessageType
    payload: Mapping
    message_id: str = field(default_factory=lambda: uuid4().hex)
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))

    def __post_init__(self):
        for name in ('workflow_id', 'correlation_id', 'sender', 'recipient', 'message_id'):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f'{name} must be nonblank')
        if not isinstance(self.message_type, MessageType):
            raise ValueError('Invalid message type')
        if not isinstance(self.created_at, datetime) or self.created_at.utcoffset() is None:
            raise ValueError('Timestamp must be timezone-aware')
        if not isinstance(self.payload, Mapping):
            raise ValueError('Payload must be an object')
        frozen = _freeze(self.payload)
        json.dumps(_thaw(frozen), allow_nan=False)
        object.__setattr__(self, 'payload', frozen)

    def to_json(self) -> str:
        return json.dumps({
            'workflow_id': self.workflow_id, 'correlation_id': self.correlation_id,
            'sender': self.sender, 'recipient': self.recipient,
            'message_type': self.message_type.value, 'payload': _thaw(self.payload),
            'message_id': self.message_id, 'created_at': self.created_at.isoformat(),
        }, allow_nan=False, ensure_ascii=False)

    @classmethod
    def from_json(cls, raw: str):
        data = json.loads(raw)
        if not isinstance(data, dict):
            raise ValueError('Message must be an object')
        data['message_type'] = MessageType(data['message_type'])
        data['created_at'] = datetime.fromisoformat(data['created_at'])
        return cls(**data)

    @classmethod
    def for_request(cls, workflow_id: str, sender: str, recipient: str, request: AgentRequest):
        payload = asdict(request)
        if request.privacy is None:
            payload.pop("privacy")
        return cls(workflow_id, request.request_id, sender, recipient,
                   MessageType.TASK_REQUEST, payload)

    @classmethod
    def for_result(cls, request_message: 'AgentMessage', result: AgentResult):
        if request_message.message_type != MessageType.TASK_REQUEST:
            raise ValueError('Expected task request')
        if result.request_id != request_message.correlation_id or result.agent_name != request_message.recipient:
            raise ValueError('Result does not match request')
        payload = asdict(result)
        payload['status'] = result.status.value
        return cls(request_message.workflow_id, result.request_id, result.agent_name,
                   request_message.sender, MessageType.TASK_RESULT if result.is_success else MessageType.ERROR, payload)
