"""Dedicated, reproducible sample index; never modify an existing unknown index."""
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from personal_ai_assistant.evaluation.sample_documents import (
    DOCLING_REPORT, SAMPLE_DIRECTORY, verify_sample_document,
)

DOCLING_INDEX = SAMPLE_DIRECTORY / "docling-query-index"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
CHUNK_TOKENS = 200
INDEX_VERSION = 1
MANIFEST = "sample-index.manifest.json"


def _write_manifest(path: Path, value: dict) -> None:
    temp = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                prefix=".", suffix=".part", delete=False) as file:
            temp = Path(file.name)
            json.dump(value, file, indent=2, sort_keys=True)
            file.write("\n")
        os.replace(temp, path)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)


def index_metadata(document: Path) -> dict:
    sample = verify_sample_document(document)
    return {"version": INDEX_VERSION, "source_sha256": sample["sha256"],
            "source_path": str(document.resolve()),
            "embedding_model": EMBEDDING_MODEL,
            "chunk_strategy": "hybrid", "max_tokens": CHUNK_TOKENS}


def verify_sample_index(index: Path = DOCLING_INDEX, document: Path = DOCLING_REPORT) -> dict:
    expected = index_metadata(document)
    try:
        metadata = json.loads((index / MANIFEST).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError("Sample index not ready. Run scripts/index_sample_documents.py; "
                         "if a partial index exists, remove that generated directory first.") from exc
    if not isinstance(metadata, dict) or any(metadata.get(key) != value for key, value in expected.items()):
        raise ValueError("Sample index is stale or incompatible; recreate only the generated sample index")
    ids = metadata.get("chunk_ids")
    if not isinstance(ids, list) or not ids or not all(isinstance(i, str) and i for i in ids) or len(set(ids)) != len(ids):
        raise ValueError("Invalid sample index manifest")
    return metadata


def verify_index_contents(store, metadata: dict) -> None:
    expected_ids = set(metadata["chunk_ids"])
    if store.get_chunk_ids() != expected_ids or store.count() != len(expected_ids):
        raise ValueError("Sample index contents differ from its manifest; recreate the generated sample index")


def prepare_sample_index(document: Path, index: Path, embedding, load_chunks, open_store) -> tuple[int, bool]:
    """Create only a dedicated new index, or verify and reuse an existing one.

    The caller supplies local embedding, Docling loader and Chroma factory.
    Interrupted creation leaves an unready directory rather than silently
    accepting partial data. No existing index is ever deleted or overwritten.
    """
    expected = index_metadata(document)
    if embedding.model_id != EMBEDDING_MODEL:
        raise ValueError("Sample index requires the configured benchmark embedding model")
    if index.exists():
        manifest = verify_sample_index(index, document)
        store = open_store(index, embedding)
        verify_index_contents(store, manifest)
        return len(manifest["chunk_ids"]), False

    chunks = load_chunks(document)
    ids = [chunk.chunk_id for chunk in chunks]
    if not ids or len(set(ids)) != len(ids):
        raise ValueError("Expected nonempty unique sample chunks")
    vectors = embedding.embed([chunk.embedding_text or chunk.text for chunk in chunks])
    if len(vectors) != len(chunks):
        raise ValueError("Sample embedding count mismatch")
    if index_metadata(document) != expected:
        raise ValueError("Sample changed during indexing")
    # Exclusive directory creation prevents writing into a pre-existing index.
    index.mkdir(parents=True, exist_ok=False)
    store = open_store(index, embedding)
    store.upsert(chunks, vectors)
    manifest = {**expected, "chunk_ids": sorted(ids)}
    verify_index_contents(store, manifest)
    _write_manifest(index / MANIFEST, manifest)
    return len(ids), True
