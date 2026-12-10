from dataclasses import dataclass


@dataclass
class SyncResult:
    added_sources: list[str]
    changed_sources: list[str]
    removed_sources: list[str]
    unchanged_sources: list[str]
    embedded_chunks: dict[str, int]
