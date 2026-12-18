from pathlib import Path
import re

from app.core.exceptions import ConfigurationError
from app.core.enums import ChunkStrategy
from app.models.chunk import DocumentChunk


def chunk_markdown(markdown: str, source: str) -> list[DocumentChunk]:
    chunks: list[DocumentChunk] = []
    # Map of heading level -> title, e.g. {1: "Project: Demo", 2: "Results"}.
    # dict is Python's Map.
    headings: dict[int, str] = {}
    # Section path, starts as the file name without ".md" ("cv.md" -> "cv").
    path = source.rsplit(".", 1)[0]
    lines: list[str] = []  # lines collected under the current heading

    # A function inside a function can read the outer variables (lines, path).
    # It changes "lines" with clear() instead of "lines = []", because assigning
    # would create a new local variable and leave the outer list untouched.
    def save() -> None:
        # In Python, join is a method of the separator: "\n".join(list)
        body = "\n".join(lines).strip()
        if body:  # an empty string counts as False
            # Every chunk starts with its path, so a lone bullet still says
            # which project or role it belongs to.
            text = f"{path}\n\n{body}"
            chunks.append(
                DocumentChunk(
                    source=source,
                    section=path,
                    chunk_index=0,
                    text=text,
                    section_text=text,
                    estimated_tokens=len(text) // 4,  # "//" = integer division (Dart: ~/)
                )
            )
        lines.clear()

    for line in markdown.splitlines():
        if line.startswith("#"):
            save()  # close the previous section BEFORE the heading changes
            title = line.lstrip("#").strip()
            level = len(line) - len(line.lstrip("#"))  # number of leading "#"
            # Dict comprehension: keep only the shallower headings, then add this one
            # (Kotlin: filterKeys).
            headings = {lvl: t for lvl, t in headings.items() if lvl < level}
            headings[level] = title
            # " > ".join(...) glues the titles together, sorted by level.
            path = " > ".join(headings[lvl] for lvl in sorted(headings))
        else:
            lines.append(line)
    save()  # the last section has no heading after it, so save it here
    return chunks


def chunk_document(
    markdown: str, source: str, strategy: ChunkStrategy = ChunkStrategy.SECTION,
) -> list[DocumentChunk]:
    if strategy == ChunkStrategy.SECTION:
        return chunk_markdown(markdown, source)
    if strategy == ChunkStrategy.BULLET:
        return chunk_markdown_bullets(markdown, source)
    raise ConfigurationError("Chunk strategy must be 'section' or 'bullet'.")


def chunk_directory(
    data_dir: Path, strategy: ChunkStrategy = ChunkStrategy.SECTION,
) -> list[DocumentChunk]:
    if not data_dir.is_dir():
        raise ConfigurationError(f"Data directory not found: {data_dir}")
    chunks: list[DocumentChunk] = []
    # glob("*.md") finds every markdown file, sorted() keeps the order stable.
    for file in sorted(data_dir.glob("*.md")):
        chunks.extend(chunk_document(file.read_text(encoding="utf-8"), source=file.name, strategy=strategy))
    return chunks


def _split_bullets_and_paragraphs(body: str) -> list[str]:
    """Keep continuation lines and nested lists with their parent bullet."""
    pieces: list[str] = []
    lines: list[str] = []
    bullet_indent: int | None = None
    blank_before = False

    def save() -> None:
        if lines:
            pieces.append("\n".join(lines).strip())
            lines.clear()

    for line in body.splitlines():
        if not line.strip():
            blank_before = True
            continue

        expanded = line.expandtabs(4)
        indent = len(expanded) - len(expanded.lstrip())
        bullet = re.match(r"^\s*(?:[-+*]|\d+[.)])\s+", expanded)

        if bullet:
            if bullet_indent is None or indent <= bullet_indent:
                save()
                bullet_indent = indent
        elif blank_before and (bullet_indent is None or indent <= bullet_indent):
            save()
            bullet_indent = None

        if blank_before and lines:
            lines.append("")
        lines.append(line)
        blank_before = False

    save()
    return pieces


def chunk_markdown_bullets(markdown: str, source: str) -> list[DocumentChunk]:
    """Split section bodies into bullets or paragraphs, retaining parent metadata.

    This handles the project's plain Markdown documents, not arbitrary Markdown
    constructs such as fenced code blocks or tables. Standalone Tech sections
    are skipped in this strategy; their content is often a list of keywords.
    """
    chunks: list[DocumentChunk] = []
    for section in chunk_markdown(markdown, source):
        headings = section.section.split(" > ")
        if headings[-1].casefold() == "tech":
            continue

        # Embed only the document title and last heading, but keep the full
        # section path in metadata so retrieval can identify the parent.
        prefix = " > ".join([headings[0], headings[-1]]) if len(headings) > 1 else headings[0]
        body = section.text.split("\n\n", 1)[1]
        for index, piece in enumerate(_split_bullets_and_paragraphs(body)):
            text = f"{prefix}\n\n{piece}"
            chunks.append(DocumentChunk(
                source=source,
                section=section.section,
                chunk_index=index,
                text=text,
                section_text=section.text,
                estimated_tokens=len(text) // 4,
            ))
    return chunks
