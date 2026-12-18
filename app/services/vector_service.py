import logging

import psycopg
from psycopg import sql

from app.config import DATABASE_URL
from app.core.exceptions import ConfigurationError, VectorStoreError
from app.core.enums import ChunkStrategy
from app.models.chunk import DocumentChunk, ChunkSearchResult
from app.services.embeddings import EMBEDDING_DIM

logger = logging.getLogger(__name__)

def _connect() -> psycopg.Connection:
    if not DATABASE_URL:
        raise ConfigurationError("DATABASE_URL must be configured.")
    return psycopg.connect(DATABASE_URL)


def _to_vector_text(vector: list[float]) -> str:
    return str(vector)


def init_schema() -> None:
    with _connect() as conn:
        conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
        conn.execute(
            sql.SQL(
                """
                CREATE TABLE IF NOT EXISTS document_chunks (
                    id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
                    source TEXT NOT NULL,
                    section TEXT NOT NULL,
                    chunk_index INTEGER NOT NULL,
                    text TEXT NOT NULL,
                    embedding vector({dim}) NOT NULL,
                    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
                )
                """
            ).format(
                dim=sql.Literal(EMBEDDING_DIM)
            )
        )
        # Create the table first so initialization also works on a fresh DB.
        conn.execute("ALTER TABLE document_chunks ADD COLUMN IF NOT EXISTS source_hash TEXT")
        conn.execute(
            "ALTER TABLE document_chunks ADD COLUMN IF NOT EXISTS "
            "chunk_strategy TEXT NOT NULL DEFAULT 'section'"
        )
        # Leave legacy rows NULL so sync can detect and rebuild their context.
        conn.execute("ALTER TABLE document_chunks ADD COLUMN IF NOT EXISTS section_text TEXT")


def replace_all_chunks(
    chunks: list[DocumentChunk], vectors: list[list[float]], *,
    source_hashes: dict[str, str] | None = None, strategy: ChunkStrategy = ChunkStrategy.SECTION,
) -> None:
    # zip(chunks, vectors) pairs chunk 1 with vector 1, chunk 2 with vector 2, ...
    # The list comprehension builds one tuple per row, in the column order of the INSERT.
    rows = [
        (chunk.source, chunk.section, chunk.chunk_index, chunk.text, _to_vector_text(vector),
         (source_hashes or {}).get(chunk.source), strategy.value, chunk.section_text)
        for chunk, vector in zip(chunks, vectors, strict=True)
    ]
    with _connect() as conn:
        # Both statements run in ONE transaction: either the old rows are replaced
        # by the new ones, or nothing changes at all.
        conn.execute("DELETE FROM document_chunks")
        with conn.cursor() as cursor:
            cursor.executemany(
                """
                INSERT INTO document_chunks (source, section, chunk_index, text, embedding, source_hash, chunk_strategy, section_text)
                VALUES (%s, %s, %s, %s, %s::vector, %s, %s, %s)
                """,
                rows,
            )


def search(query_vector: list[float], limit: int = 3) -> list[ChunkSearchResult]:
    vector_text = _to_vector_text(query_vector)
    try:
        with _connect() as conn:
            rows = conn.execute(
                """
                SELECT source, section, text, 1 - (embedding <=> %s::vector) AS score,
                       chunk_index, section_text
                FROM document_chunks
                ORDER BY embedding <=> %s::vector, source, section, chunk_index, id
                LIMIT %s
                """,
                (vector_text, vector_text, limit),
            ).fetchall()
    except psycopg.Error as error:
        # The real error (with SQL details) goes to OUR log only. The client gets a
        # short safe message, the same idea as the usage-logging error handler.
        # "from error" keeps the original error attached for debugging.
        logger.exception("Vector search failed")
        raise VectorStoreError(
            "Search is unavailable: check that the database is running and documents were ingested."
        ) from error
    return [
        ChunkSearchResult(source=row[0], section=row[1], text=row[2], score=row[3],
                          chunk_index=row[4], section_text=row[5])
        for row in rows
    ]
    
    
def get_source_hashes() -> dict[str, str | None]:
    with _connect() as conn:
        # DISTINCT returns each (source, hash) pair once, because every chunk of a
        # file repeats the same values.
        rows = conn.execute("SELECT DISTINCT source, source_hash FROM document_chunks").fetchall()
    # Dict comprehension, like the one in chunking: {"cv.md": "ab12...", ...}
    return {row[0]: row[1] for row in rows}     


def get_source_strategies() -> dict[str, set[ChunkStrategy]]:
    with _connect() as conn:
        rows = conn.execute("SELECT DISTINCT source, chunk_strategy FROM document_chunks").fetchall()
    strategies: dict[str, set[ChunkStrategy]] = {}
    for source, strategy in rows:
        try:
            parsed = ChunkStrategy(strategy)
        except ValueError:
            raise ConfigurationError("Database contains an unknown chunk strategy.") from None
        strategies.setdefault(source, set()).add(parsed)
    return strategies


def get_sources_missing_section_text() -> set[str]:
    with _connect() as conn:
        rows = conn.execute(
            "SELECT DISTINCT source FROM document_chunks "
            "WHERE section_text IS NULL OR BTRIM(section_text) = ''"
        ).fetchall()
    return {row[0] for row in rows}


def replace_source(
    source: str, source_hash: str, chunks: list[DocumentChunk], vectors: list[list[float]],
    *, strategy: ChunkStrategy = ChunkStrategy.SECTION,
) -> None:
    rows = [
        (chunk.source, chunk.section, chunk.chunk_index, chunk.text, _to_vector_text(vector),
         source_hash, strategy.value, chunk.section_text)
        for chunk, vector in zip(chunks, vectors, strict=True)
    ]
    with _connect() as conn:
        # Same transaction as before: the old rows of THIS file are swapped for the
        # new ones, and the other files are not touched.
        conn.execute("DELETE FROM document_chunks WHERE source = %s", (source,))
        with conn.cursor() as cursor:
            cursor.executemany(
                """
                INSERT INTO document_chunks (source, section, chunk_index, text, embedding, source_hash, chunk_strategy, section_text)
                VALUES (%s, %s, %s, %s, %s::vector, %s, %s, %s)
                """,
                rows,
            )
            
def delete_source(source: str) -> None:
    with _connect() as conn:
        conn.execute("DELETE FROM document_chunks WHERE source = %s", (source,))
