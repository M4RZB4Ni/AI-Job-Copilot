from unittest.mock import Mock

import pytest

from scripts import sync_documents as sync
from scripts import evaluate_retrieval as evaluation
from app.core.enums import ChunkStrategy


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
    monkeypatch.setattr(sync, "DATA_DIR", tmp_path)
    monkeypatch.setattr(sync, "CHUNK_STRATEGY", current)
    monkeypatch.setattr(sync, "init_schema", Mock())
    monkeypatch.setattr(sync, "get_source_hashes", lambda: {"demo.md": sync.file_hash(text)})
    monkeypatch.setattr(sync, "get_source_strategies", lambda: {"demo.md": {previous}})
    embed = Mock(side_effect=lambda texts: [[1.0] for _ in texts])
    replace = Mock()
    monkeypatch.setattr(sync, "embed_documents", embed)
    monkeypatch.setattr(sync, "replace_source", replace)
    monkeypatch.setattr(sync, "delete_source", Mock())

    sync.main()

    assert embed.called == rebuild
    assert replace.called == rebuild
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
