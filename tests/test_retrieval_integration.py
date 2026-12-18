"""Run with TEST_DATABASE_URL; each test owns and removes an isolated schema."""
import os
from uuid import uuid4

import psycopg
from psycopg import sql
import pytest

from app.core.enums import ChunkStrategy
from app.services import document_ingestion, retrieval, vector_service
from app.services.chunking import chunk_document


@pytest.fixture
def store(monkeypatch):
    database_url = os.environ.get("TEST_DATABASE_URL")
    if not database_url:
        pytest.skip("TEST_DATABASE_URL is not set")
    schema = "retrieval_test_" + uuid4().hex
    with psycopg.connect(database_url, connect_timeout=4) as connection:
        connection.execute(sql.SQL("CREATE SCHEMA {}").format(sql.Identifier(schema)))
    monkeypatch.setattr(vector_service, "_connect", lambda: psycopg.connect(
        database_url, options=f"-c search_path={schema},public",
    ))
    try:
        yield vector_service
    finally:
        with psycopg.connect(database_url) as connection:
            connection.execute(sql.SQL("DROP SCHEMA {} CASCADE").format(sql.Identifier(schema)))


def vector(x=1.0, y=0.0):
    return [x, y] + [0.0] * 382


def test_legacy_migration_and_sync_rebuild_missing_context(store, tmp_path, monkeypatch):
    text = "# CV\n## Skills\n- Flutter\n- PostgreSQL"
    (tmp_path / "cv.md").write_text(text, encoding="utf-8")
    store.init_schema()
    # Reproduce a table from before parent context was introduced.
    with store._connect() as connection:
        connection.execute("ALTER TABLE document_chunks DROP COLUMN section_text")
        connection.execute(
            "INSERT INTO document_chunks (source, section, chunk_index, text, embedding, source_hash, chunk_strategy) "
            "VALUES (%s, %s, %s, %s, %s::vector, %s, %s)",
            ("cv.md", "CV > Skills", 0, "- Flutter", str(vector()), document_ingestion.file_hash(text), "bullet"),
        )
    store.init_schema()
    store.init_schema()
    assert store.get_sources_missing_section_text() == {"cv.md"}
    monkeypatch.setattr(document_ingestion, "embed_documents", lambda texts: [vector() for _ in texts])

    result = document_ingestion.sync_documents(tmp_path, ChunkStrategy.BULLET)

    assert result.changed_sources == ["cv.md"]
    assert store.get_sources_missing_section_text() == set()
    results = retrieval.search_sections(vector(), limit=3)
    assert len(results) == 1
    assert results[0].section_text == "CV > Skills\n\n- Flutter\n- PostgreSQL"
    assert len(results[0].matched_bullets) == 2


def test_bulk_write_and_grouping_keep_sources_distinct_and_use_stored_context(store):
    store.init_schema()
    markdown = "# CV\n## Skills\n- Flutter\n- PostgreSQL"
    chunks = chunk_document(markdown, "a.md", ChunkStrategy.BULLET)
    chunks += chunk_document(markdown, "b.md", ChunkStrategy.BULLET)
    store.replace_all_chunks(
        chunks, [vector(), vector(0.9, 0.1), vector(0.8, 0.2), vector(0.7, 0.3)],
        source_hashes={"a.md": "hash-a", "b.md": "hash-b"}, strategy=ChunkStrategy.BULLET,
    )
    results = retrieval.search_sections(vector(), limit=3)
    assert [(r.source, r.section) for r in results] == [("a.md", "CV > Skills"), ("b.md", "CV > Skills")]
    assert [len(r.matched_bullets) for r in results] == [2, 2]
    assert results[0].score == pytest.approx(1.0)
    assert all(r.section_text == "CV > Skills\n\n- Flutter\n- PostgreSQL" for r in results)
    assert store.get_source_hashes() == {"a.md": "hash-a", "b.md": "hash-b"}
    store.delete_source("a.md")
    assert [r.source for r in retrieval.search_sections(vector())] == ["b.md"]


def test_job_analysis_with_real_retrieval_and_fake_provider(store):
    import asyncio
    import json
    from unittest.mock import AsyncMock

    from app.config import BASE_DIR
    from app.models.llm import ProviderResponse
    from app.services.llm import analyze_job_posting

    # Embeddings and PostgreSQL are real; the external LLM and usage logger are fake.
    document_ingestion.ingest_documents(BASE_DIR / "data" / "sample", ChunkStrategy.BULLET)
    posting = "Senior Flutter engineer: build secure payments with Adyen and biometric authentication."

    class FakeProvider:
        name = "fake"
        model = "fake-grounded-analysis"
        input_price_per_million = None
        output_price_per_million = None

        async def extract_structured(self, prompt, **kwargs):
            data = json.loads(prompt.split("INPUT_JSON:\n", 1)[1])
            assert data["job_posting"] == posting
            experience = next(entry for entry in data["retrieved_experience"]
                              if entry["source"] == "project-live-sportsbook.md")
            assert "Adyen" in experience["text"]
            assert "biometric authentication" in experience["text"]
            assert "matching_experience" in kwargs["schema"]["properties"]
            return ProviderResponse(
                output={
                    "role": "Flutter Engineer", "seniority": "Senior",
                    "key_requirements": ["Secure payments"], "red_flags": [],
                    "matching_experience": [{
                        "requirement": "Secure payments",
                        "experience": "Integrated Adyen, Apple Pay, and Google Pay with biometric authentication.",
                    }],
                    "tailored_suggestions": ["Highlight the sportsbook payment integration experience."],
                    "gaps": [],
                },
                model=self.model, input_tokens=100, output_tokens=50,
            )

    logger = AsyncMock()
    result = asyncio.run(analyze_job_posting(posting, provider=FakeProvider(), usage_logger=logger))
    assert "Adyen" in result.matching_experience[0].experience
    assert "sportsbook" in result.tailored_suggestions[0]
    logger.log_usage.assert_awaited_once()
