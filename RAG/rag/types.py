from dataclasses import dataclass


@dataclass(frozen=True)
class Chunk:
    source: str
    chunk_id: int
    text: str


@dataclass(frozen=True)
class SearchResult:
    chunk: Chunk
    score: float

