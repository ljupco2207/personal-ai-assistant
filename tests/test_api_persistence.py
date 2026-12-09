import asyncio
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select, func
from personal_ai_assistant.api.database import Base, Database, StoredMessage, SQLConversationStorage
from personal_ai_assistant.api.persistent_session_manager import PersistentSessionManager
from personal_ai_assistant.api.app import create_app
from personal_ai_assistant.capstone.exceptions import StorageError
from test_api_sessions import V, auth, create, Provider
from personal_ai_assistant.capstone.service import AssistantService


def setup(tmp_path):
    url = f'sqlite+aiosqlite:///{tmp_path / "test.db"}'
    async def init():
        db = Database(url)
        async with db.engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)
        await db.close()
    asyncio.run(init())
    return url


def app(url):
    manager = PersistentSessionManager(Database(url), lambda storage: AssistantService(Provider(), storage))
    return create_app(verifier=V, session_manager=manager)


def test_restart(tmp_path):
    url = setup(tmp_path)
    with TestClient(app(url)) as c:
        sid = create(c)
        body = {'session_id': sid, 'message': 'hello'}
        assert c.post('/chat', headers=auth(), json=body).json()['answer'] == '1'
        assert '"text": "3"' in c.post('/chat/stream', headers=auth(), json=body).text
    with TestClient(app(url)) as c:
        assert c.get('/sessions', headers=auth()).json() == [{'session_id': sid}]
        assert c.post('/chat', headers=auth(), json=body).json()['answer'] == '5'
        assert c.get('/sessions/'+sid, headers=auth('b')).status_code == 404
        assert c.get('/sessions', headers=auth('b')).json() == []
        for path in ['/chat', '/chat/stream']:
            assert c.post(path, headers=auth('b'), json=body).status_code == 404
        assert c.delete('/sessions/'+sid, headers=auth('b')).status_code == 404
        assert c.delete('/sessions/'+sid, headers=auth()).status_code == 204
    with TestClient(app(url)) as c:
        assert c.get('/sessions/'+sid, headers=auth()).status_code == 404
    async def count():
        db = Database(url)
        try:
            async with db.sessions() as session:
                assert await session.scalar(select(func.count()).select_from(StoredMessage)) == 0
        finally:
            await db.close()
    asyncio.run(count())


def test_storage_ownership_and_busy(tmp_path):
    url = setup(tmp_path)
    async def run():
        db = Database(url)
        m = PersistentSessionManager(db, lambda storage: AssistantService(Provider(), storage))
        try:
            a = await m.create('a')
            lease = await m.acquire('a', a.id)
            with pytest.raises(RuntimeError): await m.acquire('a', a.id)
            with pytest.raises(RuntimeError): await m.delete('a', a.id)
            with pytest.raises(KeyError): await m.acquire('b', a.id)
            with pytest.raises(StorageError): await SQLConversationStorage(db, 'b', a.id).load()
            with pytest.raises(StorageError): await SQLConversationStorage(db, 'b', a.id).save([])
            m.release(lease)
            await m.delete('a', a.id)
        finally:
            await db.close()
    asyncio.run(run())


def test_migration(tmp_path, monkeypatch):
    from alembic.config import Config
    from alembic import command
    url = f'sqlite+aiosqlite:///{tmp_path / "migration.db"}'
    monkeypatch.setenv('ASSISTANT_DATABASE_URL', url)
    config = Config('alembic.ini')
    command.upgrade(config, 'head')
    with TestClient(app(url)) as c:
        create(c)
    command.downgrade(config, 'base')
    command.upgrade(config, 'head')
    with TestClient(app(url)) as c:
        assert c.get('/sessions', headers=auth()).json() == []
