from app.core.exceptions import VectorStoreError
from app.models.chunk import MatchedBullet, SectionSearchResult
from app.services import vector_service


CANDIDATE_LIMIT = 10


def search_sections(query_vector: list[float], limit: int = 3) -> list[SectionSearchResult]:
    """Search small chunks, then return up to limit distinct parent sections.

    Only the top ten candidate chunks are considered. Several can belong to one
    parent, so fewer than limit sections may be returned. Parent text is read
    from the stored snapshot; no source files are opened during retrieval.
    """
    if not 1 <= limit <= CANDIDATE_LIMIT:
        raise ValueError("Section result limit must be between 1 and 10.")
    candidates = vector_service.search(query_vector, limit=CANDIDATE_LIMIT)
    groups: dict[tuple[str, str], SectionSearchResult] = {}
    for match in sorted(candidates, key=lambda item: item.score, reverse=True):
        if not match.section_text or not match.section_text.strip():
            raise VectorStoreError(
                "Parent section context is missing. Run python -m scripts.sync_documents before searching."
            )
        key = (match.source, match.section)
        if key not in groups:
            groups[key] = SectionSearchResult(
                source=match.source,
                section=match.section,
                text=match.text,
                score=match.score,
                section_text=match.section_text,
                matched_bullets=[],
            )
        group = groups[key]
        # The highest-scoring match was inserted first. Keep every distinct
        # matched piece from the candidate pool, in descending score order.
        if not any(bullet.chunk_index == match.chunk_index for bullet in group.matched_bullets):
            group.matched_bullets.append(MatchedBullet(
                chunk_index=match.chunk_index, text=match.text, score=match.score,
            ))
    return list(groups.values())[:limit]
