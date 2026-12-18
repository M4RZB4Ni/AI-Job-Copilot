from unittest.mock import Mock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.api.routes import search as search_route
from app.core.exceptions import VectorStoreError
from app.models.chunk import ChunkSearchResult
from app.services import retrieval


def match(source, section, index, score, parent=None):
    return ChunkSearchResult(
        source=source, section=section, chunk_index=index,
        text=f"{section}\n\n- Bullet {index}", score=score,
        section_text=parent if parent is not None else f"{source} > {section}\n\nFull parent section.",
    )


def test_groups_by_source_and_section_and_keeps_best_score_and_all_matches(monkeypatch):
    candidates = [
        match("a.md", "Actions", 1, 0.7),
        match("b.md", "Actions", 0, 0.8),
        match("a.md", "Actions", 0, 0.9),
        match("a.md", "Results", 0, 0.6),
        match("a.md", "Actions", 0, 0.9),
    ]
    search = Mock(return_value=candidates)
    monkeypatch.setattr(retrieval.vector_service, "search", search)

    results = retrieval.search_sections([1.0], limit=2)

    search.assert_called_once_with([1.0], limit=10)
    assert [(r.source, r.section) for r in results] == [("a.md", "Actions"), ("b.md", "Actions")]
    assert results[0].score == 0.9
    assert results[0].text == candidates[2].text
    assert results[0].section_text == candidates[2].section_text
    assert [b.chunk_index for b in results[0].matched_bullets] == [0, 1]
    assert [b.score for b in results[0].matched_bullets] == [0.9, 0.7]


def test_can_return_fewer_sections_than_requested(monkeypatch):
    monkeypatch.setattr(retrieval.vector_service, "search", lambda *a, **kw: [
        match("a.md", "Skills", 0, 0.9), match("a.md", "Skills", 1, 0.8),
    ])
    assert len(retrieval.search_sections([1.0], limit=3)) == 1
    monkeypatch.setattr(retrieval.vector_service, "search", lambda *a, **kw: [])
    assert retrieval.search_sections([1.0]) == []


@pytest.mark.parametrize("context", [None, "", "   "])
def test_legacy_missing_parent_context_requires_resync(monkeypatch, context):
    candidate = match("a.md", "Skills", 0, 0.9)
    candidate.section_text = context
    monkeypatch.setattr(retrieval.vector_service, "search", lambda *a, **kw: [candidate])
    with pytest.raises(VectorStoreError, match="sync_documents"):
        retrieval.search_sections([1.0])


@pytest.mark.parametrize("limit", [0, 11])
def test_invalid_limit_fails_before_search(monkeypatch, limit):
    search = Mock()
    monkeypatch.setattr(retrieval.vector_service, "search", search)
    with pytest.raises(ValueError):
        retrieval.search_sections([1.0], limit)
    search.assert_not_called()


def test_search_endpoint_serializes_parent_context_and_matched_bullets(monkeypatch):
    monkeypatch.setattr(search_route, "embed_query", lambda query: [1.0])
    monkeypatch.setattr(retrieval.vector_service, "search", lambda *a, **kw: [
        match("a.md", "Skills", 0, 0.9), match("a.md", "Skills", 1, 0.8),
    ])
    app = FastAPI()
    app.include_router(search_route.router)
    with TestClient(app) as client:
        response = client.post("/search", json={"query": "Flutter libraries", "limit": 3})
    assert response.status_code == 200
    results = response.json()
    assert len(results) == 1
    assert results[0]["section_text"] == "a.md > Skills\n\nFull parent section."
    assert len(results[0]["matched_bullets"]) == 2
    assert results[0]["score"] == 0.9


def test_small_to_big_evaluation_requires_bullet_corpus(monkeypatch):
    from app.core.enums import ChunkStrategy, RetrievalMode
    from scripts import evaluate_retrieval as evaluation

    monkeypatch.setattr(evaluation, "CHUNK_STRATEGY", ChunkStrategy.SECTION)
    check = Mock()
    monkeypatch.setattr(evaluation, "check_table_matches_sample", check)
    with pytest.raises(SystemExit, match="CHUNK_STRATEGY=bullet"):
        evaluation.main(RetrievalMode.SMALL_TO_BIG)
    check.assert_not_called()
