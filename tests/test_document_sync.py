from unittest.mock import Mock

import pytest

from app.services import document_ingestion as sync
from scripts import evaluate_retrieval as evaluation
from app.core.enums import ChunkStrategy


@pytest.fixture(autouse=True)
def stored_context_is_current(monkeypatch):
    monkeypatch.setattr(sync, "get_sources_missing_section_text", lambda: set())


@pytest.mark.parametrize("previous,current,rebuild", [
    (ChunkStrategy.SECTION, ChunkStrategy.BULLET, True),
    (ChunkStrategy.BULLET, ChunkStrategy.SECTION, True),
    (ChunkStrategy.BULLET, ChunkStrategy.BULLET, False),
])
def test_sync_rebuilds_on_strategy_change_with_unchanged_text(
    tmp_path, monkeypatch, previous, current, rebuild,
):
    text = "# Demo\n## Actions\n- Built it.\n- Shipped it."
    (tmp_path / "demo.md").write_text(text, encoding="utf-8")
    monkeypatch.setattr(sync, "init_schema", Mock())
    monkeypatch.setattr(sync, "get_source_hashes", lambda: {"demo.md": sync.file_hash(text)})
    monkeypatch.setattr(sync, "get_source_strategies", lambda: {"demo.md": {previous}})
    embed = Mock(side_effect=lambda texts: [[1.0] for _ in texts])
    replace = Mock()
    monkeypatch.setattr(sync, "embed_documents", embed)
    monkeypatch.setattr(sync, "replace_source", replace)
    monkeypatch.setattr(sync, "delete_source", Mock())

    result = sync.sync_documents(tmp_path, current)

    assert embed.called == rebuild
    assert replace.called == rebuild
    assert result.changed_sources == (["demo.md"] if rebuild else [])
    assert result.unchanged_sources == ([] if rebuild else ["demo.md"])
    if rebuild:
        args, kwargs = replace.call_args
        assert kwargs == {"strategy": current}
        assert args[1] == sync.file_hash(text)
        assert len(args[2]) == (2 if current == ChunkStrategy.BULLET else 1)
        assert all(chunk.section == "Demo > Actions" for chunk in args[2])


def test_evaluation_rejects_different_or_mixed_stored_strategies(tmp_path, monkeypatch):
    text = "# Demo\n- Built it."
    (tmp_path / "demo.md").write_text(text, encoding="utf-8")
    monkeypatch.setattr(evaluation, "SAMPLE_DIR", tmp_path)
    monkeypatch.setattr(evaluation, "CHUNK_STRATEGY", ChunkStrategy.BULLET)
    monkeypatch.setattr(evaluation, "get_source_hashes", lambda: {"demo.md": sync.file_hash(text)})
    for stored in ({ChunkStrategy.SECTION}, {ChunkStrategy.SECTION, ChunkStrategy.BULLET}):
        monkeypatch.setattr(evaluation, "get_source_strategies", lambda: {"demo.md": stored})
        with pytest.raises(SystemExit, match="CHUNK_STRATEGY"):
            evaluation.check_table_matches_sample()
    monkeypatch.setattr(evaluation, "get_source_strategies", lambda: {"demo.md": {ChunkStrategy.BULLET}})
    evaluation.check_table_matches_sample()


def test_sync_reconciles_added_edited_empty_and_removed_sources(tmp_path, monkeypatch, capsys):
    files = {
        "added.md": "# Added\n- New content.",
        "edited.md": "# Edited\n- Updated content.",
        "empty.md": "# Empty",
        "same.md": "# Same\n- Unchanged content.",
    }
    for name, text in files.items():
        (tmp_path / name).write_text(text, encoding="utf-8")
    stored = {
        "edited.md": sync.file_hash("old text"),
        "empty.md": sync.file_hash("old text"),
        "same.md": sync.file_hash(files["same.md"]),
        "removed.md": sync.file_hash("old text"),
    }
    monkeypatch.setattr(sync, "init_schema", Mock())
    monkeypatch.setattr(sync, "get_source_hashes", lambda: stored)
    monkeypatch.setattr(sync, "get_source_strategies", lambda: {
        name: {ChunkStrategy.SECTION} for name in stored
    })
    embed = Mock(side_effect=lambda texts: [[1.0] for _ in texts])
    replace = Mock()
    delete = Mock()
    monkeypatch.setattr(sync, "embed_documents", embed)
    monkeypatch.setattr(sync, "replace_source", replace)
    monkeypatch.setattr(sync, "delete_source", delete)

    result = sync.sync_documents(tmp_path, ChunkStrategy.SECTION)

    assert result.added_sources == ["added.md"]
    assert result.changed_sources == ["edited.md", "empty.md"]
    assert result.removed_sources == ["removed.md"]
    assert result.unchanged_sources == ["same.md"]
    assert result.embedded_chunks == {"added.md": 1, "edited.md": 1}
    assert embed.call_count == 2
    assert [call.args[0] for call in replace.call_args_list] == ["added.md", "edited.md"]
    assert [call.args[0] for call in delete.call_args_list] == ["empty.md", "removed.md"]
    assert capsys.readouterr().out == ""


def test_sync_embedding_failure_preserves_existing_source(tmp_path, monkeypatch):
    (tmp_path / "demo.md").write_text("# Demo\nNew text.", encoding="utf-8")
    monkeypatch.setattr(sync, "init_schema", Mock())
    monkeypatch.setattr(sync, "get_source_hashes", lambda: {"demo.md": "old-hash"})
    monkeypatch.setattr(sync, "get_source_strategies", lambda: {"demo.md": {ChunkStrategy.SECTION}})
    monkeypatch.setattr(sync, "embed_documents", Mock(side_effect=RuntimeError("Model unavailable")))
    replace = Mock()
    delete = Mock()
    monkeypatch.setattr(sync, "replace_source", replace)
    monkeypatch.setattr(sync, "delete_source", delete)

    with pytest.raises(RuntimeError, match="Model unavailable"):
        sync.sync_documents(tmp_path, ChunkStrategy.SECTION)
    replace.assert_not_called()
    delete.assert_not_called()


def test_sync_rebuilds_legacy_source_with_missing_parent_context(tmp_path, monkeypatch):
    text = "# Demo\n## Actions\n- Built it.\n- Shipped it."
    (tmp_path / "demo.md").write_text(text, encoding="utf-8")
    monkeypatch.setattr(sync, "init_schema", Mock())
    monkeypatch.setattr(sync, "get_source_hashes", lambda: {"demo.md": sync.file_hash(text)})
    monkeypatch.setattr(sync, "get_source_strategies", lambda: {"demo.md": {ChunkStrategy.BULLET}})
    monkeypatch.setattr(sync, "get_sources_missing_section_text", lambda: {"demo.md"})
    monkeypatch.setattr(sync, "embed_documents", lambda texts: [[1.0] for _ in texts])
    replace = Mock()
    monkeypatch.setattr(sync, "replace_source", replace)

    result = sync.sync_documents(tmp_path, ChunkStrategy.BULLET)

    assert result.changed_sources == ["demo.md"]
    assert all("- Built it.\n- Shipped it." in c.section_text for c in replace.call_args.args[2])
