"""Durable JSON records; SQLite transactions fence duplicate reservations."""
import sqlite3
from contextlib import contextmanager
from .recovery import IdempotencyRecord, OperationStatus, IdempotencyConflictError

class SQLiteStore:
    def __init__(self, path):
        self.path = str(path)
        if self.path == ':memory:':
            raise ValueError('Use a durable file')
        with self.transaction() as db:
            db.execute('CREATE TABLE IF NOT EXISTS operations (scope TEXT, key TEXT, hash TEXT, status TEXT, result TEXT, PRIMARY KEY(scope,key))')
            db.execute('CREATE TABLE IF NOT EXISTS checkpoints (scope TEXT, workflow TEXT, task TEXT, status TEXT, result TEXT, PRIMARY KEY(scope,workflow,task))')
            db.execute('CREATE TABLE IF NOT EXISTS manifests (scope TEXT, workflow TEXT, hash TEXT, PRIMARY KEY(scope,workflow))')
    @contextmanager
    def transaction(self):
        db = sqlite3.connect(self.path, timeout=5)
        try:
            db.execute('BEGIN IMMEDIATE')
            yield db
            db.commit()
        except BaseException:
            db.rollback()
            raise
        finally:
            db.close()
    def reserve(self, record):
        with self.transaction() as db:
            row = db.execute('SELECT hash,status,result FROM operations WHERE scope=? AND key=?',(record.scope,record.key)).fetchone()
            if row:
                if row[0] != record.request_hash:
                    raise IdempotencyConflictError('Conflicting request')
                return IdempotencyRecord(record.scope,record.key,row[0],OperationStatus(row[1]),row[2]),False
            db.execute('INSERT INTO operations VALUES (?,?,?,?,?)',(record.scope,record.key,record.request_hash,record.status.value,record.result))
            return record,True
    def finish(self, record):
        if record.status == OperationStatus.IN_PROGRESS:
            raise IdempotencyConflictError('Invalid transition')
        with self.transaction() as db:
            cursor=db.execute("UPDATE operations SET status=?,result=? WHERE scope=? AND key=? AND hash=? AND status='in_progress'",(record.status.value,record.result,record.scope,record.key,record.request_hash))
            if cursor.rowcount != 1:
                raise IdempotencyConflictError('Invalid transition')
    def bind(self, scope, workflow, fingerprint):
        with self.transaction() as db:
            db.execute('INSERT OR IGNORE INTO manifests VALUES (?,?,?)',(scope,workflow,fingerprint))
            if db.execute('SELECT hash FROM manifests WHERE scope=? AND workflow=?',(scope,workflow)).fetchone()[0] != fingerprint:
                raise ValueError('Workflow definition changed')
    def claim(self, scope, workflow, task):
        with self.transaction() as db:
            row=db.execute('SELECT status,result FROM checkpoints WHERE scope=? AND workflow=? AND task=?',(scope,workflow,task)).fetchone()
            if row:
                return row
            db.execute('INSERT INTO checkpoints VALUES (?,?,?,?,?)',(scope,workflow,task,'running',None))
            return None
    def finish_task(self, scope, workflow, task, status, result=None):
        if status not in ('success','failed','unknown'):
            raise ValueError('Invalid status')
        with self.transaction() as db:
            if db.execute("UPDATE checkpoints SET status=?,result=? WHERE scope=? AND workflow=? AND task=? AND status='running'",(status,result,scope,workflow,task)).rowcount != 1:
                raise ValueError('Invalid transition')
