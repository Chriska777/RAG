import math
from typing import Protocol

from rag.types import Chunk, SearchResult


class EmbeddingModel(Protocol):
    def embed(self, texts: list[str]) -> list[list[float]]:
        """Convert each text into one vector."""


class EmbeddingVectorStore:
    """Vector store that retrieves chunks by embedding cosine similarity."""

    def __init__(self, embedder: EmbeddingModel) -> None:
        self.embedder = embedder
        self.chunks: list[Chunk] = []
        self.vectors: list[list[float]] = []

    def build(self, chunks: list[Chunk]) -> None:
        self.chunks = chunks
        self.vectors = self.embedder.embed([chunk.text for chunk in chunks])

    def search(self, query: str, top_k: int = 4) -> list[SearchResult]:
        query_vector = self.embedder.embed([query])[0]
        scored = [
            SearchResult(chunk=chunk, score=_cosine_similarity(query_vector, vector))
            for chunk, vector in zip(self.chunks, self.vectors)
        ]
        scored.sort(key=lambda result: result.score, reverse=True)
        return [result for result in scored[:top_k] if result.score > 0]


def _cosine_similarity(left: list[float], right: list[float]) -> float:
    dot = sum(a * b for a, b in zip(left, right))
    left_norm = math.sqrt(sum(value * value for value in left))
    right_norm = math.sqrt(sum(value * value for value in right))
    if left_norm == 0 or right_norm == 0:
        return 0.0
    return dot / (left_norm * right_norm)
