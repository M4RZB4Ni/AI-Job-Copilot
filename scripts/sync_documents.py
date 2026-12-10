from app.config import CHUNK_STRATEGY, DATA_DIR
from app.services.document_ingestion import sync_documents


def main() -> None:
    result = sync_documents(DATA_DIR, CHUNK_STRATEGY)
    for source, chunk_count in result.embedded_chunks.items():
        print(f"  embedded {source}: {chunk_count} chunks")
    for source in result.removed_sources:
        print(f"  removed {source}")
    print(
        f"Strategy: {CHUNK_STRATEGY.value}. Done. "
        f"{len(result.added_sources)} added, {len(result.changed_sources)} changed, "
        f"{len(result.removed_sources)} removed, {len(result.unchanged_sources)} unchanged."
    )


if __name__ == "__main__":
    main()
