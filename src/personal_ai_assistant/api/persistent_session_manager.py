"""Durable metadata with single-process generation leases."""
import asyncio
from uuid import uuid4
from sqlalchemy.exc import SQLAlchemyError
from .session_manager import Session
from .database import Database, SQLConversationStorage
from personal_ai_assistant.capstone.exceptions import StorageError


class PersistentSessionManager:
    def __init__(self, database: Database, factory):
        self.database, self.factory = database, factory
        self._lock = asyncio.Lock()
        self._active: dict[str, Session] = {}

    def _session(self, owner, session_id):
        return Session(session_id, owner, self.factory(SQLConversationStorage(self.database, owner, session_id)))

    async def create(self, owner):
        session = self._session(owner, str(uuid4()))
        try:
            await self.database.create(owner, session.id)
        except SQLAlchemyError as exc:
            raise StorageError('Session creation failed') from exc
        return session

    async def list(self, owner):
        try:
            return [self._session(owner, sid) for sid in await self.database.ids(owner)]
        except SQLAlchemyError as exc:
            raise StorageError('Session listing failed') from exc

    async def get(self, owner, session_id):
        try:
            async with self.database.sessions() as db:
                await self.database.require(db, owner, session_id)
        except SQLAlchemyError as exc:
            raise StorageError('Session lookup failed') from exc
        return self._session(owner, session_id)

    async def acquire(self, owner, session_id):
        async with self._lock:
            session = await self.get(owner, session_id)
            active = self._active.get(session_id)
            if active is not None and active.busy:
                raise RuntimeError('Session busy')
            session.busy = True
            self._active[session_id] = session
            return session

    async def delete(self, owner, session_id):
        async with self._lock:
            await self.get(owner, session_id)
            active = self._active.get(session_id)
            if active is not None and active.busy:
                raise RuntimeError('Session busy')
            try:
                await self.database.delete(owner, session_id)
            except SQLAlchemyError as exc:
                raise StorageError('Session deletion failed') from exc
            self._active.pop(session_id, None)

    def release(self, session):
        session.busy = False
        if self._active.get(session.id) is session:
            self._active.pop(session.id, None)
