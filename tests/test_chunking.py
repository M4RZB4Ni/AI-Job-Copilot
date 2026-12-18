from app.services.chunking import chunk_markdown, chunk_markdown_bullets
from app.services.chunking import chunk_directory
from app.core.exceptions import ConfigurationError
from app.core.enums import ChunkStrategy
import pytest

SAMPLE = """# Project: Demo

## Actions
- Built a thing.
- Shipped it.

## Results
- Made it faster.
"""


def test_sections_become_chunks_with_full_path():
    chunks = chunk_markdown(SAMPLE, source="demo.md")
    assert [c.section for c in chunks] == ["Project: Demo > Actions", "Project: Demo > Results"]
    assert all(c.source == "demo.md" for c in chunks)
    assert all(c.section_text == c.text for c in chunks)
    assert "Built a thing." in chunks[0].text


def test_empty_sections_are_skipped():
    assert chunk_markdown("# Title\n\n## Empty\n", source="x.md") == []


def test_bullets_keep_parent_path_and_use_only_title_and_last_heading():
    markdown = "# CV\n## Experience\n### Actions\n- Built it.\n- Shipped it.\n"
    chunks = chunk_markdown_bullets(markdown, "cv.md")
    assert [c.text for c in chunks] == [
        "CV > Actions\n\n- Built it.", "CV > Actions\n\n- Shipped it.",
    ]
    assert [c.chunk_index for c in chunks] == [0, 1]
    assert all(c.section == "CV > Experience > Actions" for c in chunks)
    assert all(c.source == "cv.md" for c in chunks)
    assert all(c.section_text == "CV > Experience > Actions\n\n- Built it.\n- Shipped it." for c in chunks)
    assert "Shipped it." not in chunks[0].text


def test_paragraphs_are_split_but_wrapped_lines_stay_together():
    chunks = chunk_markdown_bullets("# Demo\nFirst line\nwraps here.\n\nSecond paragraph.", "demo.md")
    assert [c.text for c in chunks] == [
        "Demo\n\nFirst line\nwraps here.", "Demo\n\nSecond paragraph.",
    ]


def test_multiline_and_nested_bullets_stay_with_their_parent():
    markdown = """# Demo
## Actions
- Built a system
  with caching.
  - Offline storage

  - Background sync
- Shipped it.

A separate paragraph.
"""
    chunks = chunk_markdown_bullets(markdown, "demo.md")
    assert len(chunks) == 3
    assert "with caching." in chunks[0].text
    assert "Offline storage" in chunks[0].text
    assert "Background sync" in chunks[0].text
    assert chunks[1].text.endswith("- Shipped it.")
    assert chunks[2].text.endswith("A separate paragraph.")


def test_unordered_and_numbered_list_items_are_split():
    chunks = chunk_markdown_bullets("# Demo\n* One\n+ Two\n1. Three\n2) Four", "demo.md")
    assert len(chunks) == 4


def test_bullet_strategy_skips_tech_but_keeps_skills():
    markdown = "# CV\n## Skills\n- Bloc, Riverpod\n## Tech\nFlutter, Dart\n## Results\n- Shipped."
    chunks = chunk_markdown_bullets(markdown, "cv.md")
    assert [c.section for c in chunks] == ["CV > Skills", "CV > Results"]
    assert [c.chunk_index for c in chunks] == [0, 0]


def test_bullet_strategy_handles_empty_documents_and_headingless_text():
    assert chunk_markdown_bullets("# Empty\n## Section\n", "empty.md") == []
    chunks = chunk_markdown_bullets("First paragraph.\n\nSecond paragraph.", "notes.md")
    assert [c.text for c in chunks] == [
        "notes\n\nFirst paragraph.", "notes\n\nSecond paragraph.",
    ]


def test_directory_selects_strategy_and_defaults_to_sections(tmp_path):
    (tmp_path / "demo.md").write_text(SAMPLE, encoding="utf-8")
    assert len(chunk_directory(tmp_path)) == 2
    assert len(chunk_directory(tmp_path, strategy=ChunkStrategy.BULLET)) == 3
    with pytest.raises(ConfigurationError):
        chunk_directory(tmp_path, strategy="typo")
