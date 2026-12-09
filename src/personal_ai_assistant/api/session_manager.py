"""Single-process, event-loop-confined conversation ownership and leases."""
from dataclasses import dataclass
from uuid import uuid4
from collections.abc import Callable
from personal_ai_assistant.capstone.service import AssistantService


@dataclass
class Session:
    id: str
    owner: str
    service: AssistantService
    busy: bool = False


class SessionManager:
    def __init__(self, factory: Callable[[], AssistantService]):
        self.factory = factory
        self._sessions: dict[str, Session] = {}

    def create(self, owner: str) -> Session:
        session = Session(str(uuid4()), owner, self.factory())
        self._sessions[session.id] = session
        return session

    def get(self, owner: str, session_id: str) -> Session:
        session = self._sessions.get(session_id)
        if session is None or session.owner != owner:
            raise KeyError(session_id)
        return session

    def list(self, owner: str) -> list[Session]:
        return [s for s in self._sessions.values() if s.owner == owner]

    def acquire(self, owner: str, session_id: str) -> Session:
        session = self.get(owner, session_id)
        if session.busy:
            raise RuntimeError('Session busy')
        session.busy = True
        return session

    def delete(self, owner: str, session_id: str) -> None:
        session = self.acquire(owner, session_id)
        del self._sessions[session.id]
