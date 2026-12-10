from unittest.mock import Mock

import pytest

from app.core.enums import ChunkStrategy
from app.core.exceptions import ConfigurationError
from app.services import document_ingestion as ingestion


def test_ingestion_replaces_collection_with_matching_hashes_and_vectors(tmp_path, monkeypatch, capsys):
    text = "# CV\n## Skills\n- Flutter\n- PostgreSQL"
    (tmp_path / "cv.md").write_text(text, encoding="utf-8")
    vectors = [[1.0], [2.0]]
    embed = Mock(return_value=vectors)
    replace = Mock()
    monkeypatch.setattr(ingestion, "embed_documents", embed)
    monkeypatch.setattr(ingestion, "init_schema", Mock())
    monkeypatch.setattr(ingestion, "replace_all_chunks", replace)

    count = ingestion.ingest_documents(tmp_path, ChunkStrategy.BULLET)

    assert count == 2
    chunks, saved_vectors = replace.call_args.args
    assert [chunk.text for chunk in chunks] == embed.call_args.args[0]
    assert saved_vectors == vectors
    assert replace.call_args.kwargs == {
        "source_hashes": {"cv.md": ingestion.file_hash(text)},
        "strategy": ChunkStrategy.BULLET,
    }
    assert capsys.readouterr().out == ""


@pytest.mark.parametrize("contents", [None, "# Empty"])
def test_ingestion_with_no_chunks_preserves_existing_collection(tmp_path, monkeypatch, contents):
    if contents is not None:
        (tmp_path / "empty.md").write_text(contents, encoding="utf-8")
    embed = Mock()
    initialize = Mock()
    replace = Mock()
    monkeypatch.setattr(ingestion, "embed_documents", embed)
    monkeypatch.setattr(ingestion, "init_schema", initialize)
    monkeypatch.setattr(ingestion, "replace_all_chunks", replace)

    assert ingestion.ingest_documents(tmp_path, ChunkStrategy.SECTION) == 0
    embed.assert_not_called()
    initialize.assert_not_called()
    replace.assert_not_called()


def test_ingestion_does_not_replace_collection_when_embedding_fails(tmp_path, monkeypatch):
    (tmp_path / "cv.md").write_text("# CV\n- Flutter", encoding="utf-8")
    monkeypatch.setattr(ingestion, "embed_documents", Mock(side_effect=RuntimeError("Model unavailable")))
    replace = Mock()
    monkeypatch.setattr(ingestion, "replace_all_chunks", replace)
    with pytest.raises(RuntimeError, match="Model unavailable"):
        ingestion.ingest_documents(tmp_path, ChunkStrategy.SECTION)
    replace.assert_not_called()


@pytest.mark.parametrize("operation", [ingestion.ingest_documents, ingestion.sync_documents])
def test_missing_directory_fails_before_database_access(tmp_path, monkeypatch, operation):
    initialize = Mock()
    monkeypatch.setattr(ingestion, "init_schema", initialize)
    with pytest.raises(ConfigurationError, match="Data directory not found"):
        operation(tmp_path / "missing", ChunkStrategy.SECTION)
    initialize.assert_not_called()
