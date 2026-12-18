import hashlib
from pathlib import Path

from app.core.enums import ChunkStrategy
from app.core.exceptions import ConfigurationError
from app.models.ingestion import SyncResult
from app.services.chunking import chunk_document
from app.services.embeddings import embed_documents
from app.services.vector_service import (
    delete_source,
    get_source_hashes,
    get_source_strategies,
    get_sources_missing_section_text,
    init_schema,
    replace_all_chunks,
    replace_source,
)


def file_hash(text: str) -> str:
    """Fingerprint source text so synchronization can detect content changes."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _read_documents(data_dir: Path) -> dict[str, str]:
    if not data_dir.is_dir():
        raise ConfigurationError(f"Data directory not found: {data_dir}")
    return {
        path.name: path.read_text(encoding="utf-8")
        for path in sorted(data_dir.glob("*.md"))
    }


def ingest_documents(data_dir: Path, strategy: ChunkStrategy) -> int:
    """Rebuild the collection and return its chunk count.

    If there are no chunks, preserve the existing collection. Embedding completes
    before replacing rows, and replacement is atomic in the vector service.
    """
    files = _read_documents(data_dir)
    chunks = [
        chunk
        for name, text in files.items()
        for chunk in chunk_document(text, source=name, strategy=strategy)
    ]
    if not chunks:
        return 0

    vectors = embed_documents([chunk.text for chunk in chunks])
    init_schema()
    hashes = {name: file_hash(text) for name, text in files.items()}
    replace_all_chunks(chunks, vectors, source_hashes=hashes, strategy=strategy)
    return len(chunks)


def sync_documents(data_dir: Path, strategy: ChunkStrategy) -> SyncResult:
    """Reconcile the stored collection with the directory, one source at a time.

    Sources absent from this directory are removed from the database. A source
    with no chunks also has its old rows removed. Unchanged sources are skipped.
    """
    files = _read_documents(data_dir)
    init_schema()
    stored = get_source_hashes()
    strategies = get_source_strategies()
    missing_context = get_sources_missing_section_text()
    hashes = {name: file_hash(text) for name, text in files.items()}

    added = [name for name in files if name not in stored]
    changed = [
        name for name in files if name in stored and (
            stored[name] != hashes[name] or strategies.get(name) != {strategy}
            or name in missing_context
        )
    ]
    removed = [name for name in stored if name not in files]
    unchanged = [name for name in files if name not in added and name not in changed]
    embedded_chunks: dict[str, int] = {}

    for name in added + changed:
        chunks = chunk_document(files[name], source=name, strategy=strategy)
        if not chunks:
            delete_source(name)
            continue
        vectors = embed_documents([chunk.text for chunk in chunks])
        replace_source(name, hashes[name], chunks, vectors, strategy=strategy)
        embedded_chunks[name] = len(chunks)

    for name in removed:
        delete_source(name)

    return SyncResult(
        added_sources=added,
        changed_sources=changed,
        removed_sources=removed,
        unchanged_sources=unchanged,
        embedded_chunks=embedded_chunks,
    )
