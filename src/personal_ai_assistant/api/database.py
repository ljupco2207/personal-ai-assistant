"""SQLAlchemy schema and owner-scoped conversation storage."""
from sqlalchemy import ForeignKey, String, Text, Integer, select, delete, event
from sqlalchemy.ext.asyncio import create_async_engine, async_sessionmaker
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column
from sqlalchemy.exc import SQLAlchemyError
from personal_ai_assistant.capstone.models import Message, Role
from personal_ai_assistant.capstone.exceptions import StorageError


class Base(DeclarativeBase):
    pass


class Conversation(Base):
    __tablename__ = 'api_conversations'
    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    owner: Mapped[str] = mapped_column(String(255), index=True)


class StoredMessage(Base):
    __tablename__ = 'api_messages'
    conversation_id: Mapped[str] = mapped_column(ForeignKey('api_conversations.id', ondelete='CASCADE'), primary_key=True)
    sequence: Mapped[int] = mapped_column(Integer, primary_key=True)
    role: Mapped[str] = mapped_column(String(16))
    content: Mapped[str] = mapped_column(Text)


class Database:
    def __init__(self, url: str):
        self.engine = create_async_engine(url)
        if self.engine.url.get_backend_name() == 'sqlite':
            @event.listens_for(self.engine.sync_engine, 'connect')
            def foreign_keys(connection, _):
                cursor = connection.cursor()
                cursor.execute('PRAGMA foreign_keys=ON')
                cursor.close()
        self.sessions = async_sessionmaker(self.engine, expire_on_commit=False)

    async def check_ready(self):
        async with self.sessions() as db:
            await db.execute(select(Conversation.id).limit(1))
            await db.execute(select(StoredMessage.sequence).limit(1))

    async def close(self):
        await self.engine.dispose()

    async def create(self, owner, session_id):
        async with self.sessions.begin() as db:
            db.add(Conversation(id=session_id, owner=owner))

    async def ids(self, owner):
        async with self.sessions() as db:
            return list((await db.scalars(select(Conversation.id).where(Conversation.owner == owner).order_by(Conversation.id))).all())

    async def require(self, db, owner, session_id):
        found = await db.scalar(select(Conversation.id).where(Conversation.id == session_id, Conversation.owner == owner))
        if found is None:
            raise KeyError(session_id)

    async def delete(self, owner, session_id):
        async with self.sessions.begin() as db:
            result = await db.execute(delete(Conversation).where(Conversation.id == session_id, Conversation.owner == owner))
            if result.rowcount != 1:
                raise KeyError(session_id)


class SQLConversationStorage:
    def __init__(self, database: Database, owner: str, session_id: str):
        self.database, self.owner, self.session_id = database, owner, session_id

    async def load(self) -> list[Message]:
        try:
            async with self.database.sessions() as db:
                await self.database.require(db, self.owner, self.session_id)
                rows = await db.scalars(select(StoredMessage).join(Conversation).where(Conversation.id == self.session_id, Conversation.owner == self.owner).order_by(StoredMessage.sequence))
                return [Message(Role(row.role), row.content) for row in rows]
        except (SQLAlchemyError, KeyError, ValueError) as exc:
            raise StorageError('Unable to load history') from exc

    async def save(self, messages: list[Message]) -> None:
        try:
            async with self.database.sessions.begin() as db:
                await self.database.require(db, self.owner, self.session_id)
                await db.execute(delete(StoredMessage).where(StoredMessage.conversation_id == self.session_id))
                db.add_all([StoredMessage(conversation_id=self.session_id, sequence=i, role=m.role.value, content=m.content) for i, m in enumerate(messages)])
        except (SQLAlchemyError, KeyError, ValueError) as exc:
            raise StorageError('Unable to save history') from exc
