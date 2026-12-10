from app.config import CHUNK_STRATEGY, DATA_DIR
from app.services.document_ingestion import ingest_documents


def main() -> None:
    chunk_count = ingest_documents(DATA_DIR, CHUNK_STRATEGY)
    if not chunk_count:
        print(f"No chunks found in {DATA_DIR}")
        return
    print(f"Ingested {chunk_count} {CHUNK_STRATEGY.value} chunks from {DATA_DIR}")


if __name__ == "__main__":
    main()
