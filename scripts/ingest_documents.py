from app.config import CHUNK_STRATEGY, DATA_DIR
from app.core.exceptions import ConfigurationError
from app.services.chunking import chunk_document
from app.services.embeddings import embed_documents
from app.services.vector_service import init_schema, replace_all_chunks
from scripts.sync_documents import file_hash


def main() -> None:
    if not DATA_DIR.is_dir():
        raise ConfigurationError(f"Data directory not found: {DATA_DIR}")
    files = {p.name: p.read_text(encoding="utf-8") for p in sorted(DATA_DIR.glob("*.md"))}
    chunks = [chunk for name, text in files.items()
              for chunk in chunk_document(text, name, strategy=CHUNK_STRATEGY)]
    if not chunks:
        print(f"No chunks found in {DATA_DIR}")
        return
    # Same two steps as the earlier demo: chunk the files, then embed every chunk.
    vectors = embed_documents([chunk.text for chunk in chunks])
    init_schema()
    source_hashes = {name: file_hash(text) for name, text in files.items()}
    replace_all_chunks(chunks, vectors, source_hashes=source_hashes, strategy=CHUNK_STRATEGY)
    print(f"Ingested {len(chunks)} {CHUNK_STRATEGY.value} chunks from {DATA_DIR}")


if __name__ == "__main__":
    main()
