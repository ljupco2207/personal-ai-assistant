"""Persistent parent lookup for a single authorized corpus."""
import json
import sqlite3
from contextlib import closing
from dataclasses import asdict
from pathlib import Path
from typing import Protocol
from personal_ai_assistant.rag.document import DocumentChunk, DocumentProvenance
from personal_ai_assistant.rag.parent_child_chunker import ParentGroup

class ParentDocumentStore(Protocol):
    def get_parent(self, child: DocumentChunk) -> DocumentChunk | None: ...

class SQLiteParentDocumentStore:
    def __init__(self, path: Path):
        self.path = path
        with closing(sqlite3.connect(path)) as db, db:
            db.execute('CREATE TABLE IF NOT EXISTS parents (id TEXT PRIMARY KEY, payload TEXT NOT NULL)')
            db.execute('CREATE TABLE IF NOT EXISTS associations (child_id TEXT PRIMARY KEY, parent_id TEXT NOT NULL)')

    def replace_all(self, groups: list[ParentGroup]) -> None:
        """Atomically replace the parent snapshot for this corpus."""
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute('DELETE FROM associations')
            db.execute('DELETE FROM parents')
            for group in groups:
                db.execute('INSERT INTO parents VALUES (?, ?)', (group.parent.chunk_id, json.dumps(asdict(group.parent))))
                db.executemany('INSERT INTO associations VALUES (?, ?)', [(c, group.parent.chunk_id) for c in group.child_ids])

    def get_parent(self, child: DocumentChunk) -> DocumentChunk | None:
        with closing(sqlite3.connect(self.path)) as db:
            row = db.execute('SELECT payload FROM parents JOIN associations ON parents.id=associations.parent_id WHERE child_id=?', (child.chunk_id,)).fetchone()
        if row is None:
            return None
        data = json.loads(row[0])
        data['provenance'] = tuple(DocumentProvenance(**p) for p in data['provenance'])
        parent = DocumentChunk(**data)
        if (parent.document_id, parent.source, parent.page, parent.section) != (child.document_id, child.source, child.page, child.section):
            raise ValueError('Parent scope mismatch')
        return parent
