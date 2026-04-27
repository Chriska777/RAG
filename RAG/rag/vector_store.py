import json
import math
import re
from collections import Counter
from pathlib import Path

from rag.types import Chunk, SearchResult


TOKEN_RE = re.compile(r"[A-Za-z0-9_]+|[\u4e00-\u9fff]")
STOP_WORDS = {
    "的",
    "了",
    "是",
    "在",
    "和",
    "与",
    "或",
    "也",
    "它",
    "这",
    "那",
    "什",
    "么",
    "吗",
    "呢",
    "啊",
    "把",
    "被",
    "对",
    "中",
    "里",
}


def tokenize(text: str) -> list[str]:
    return [
        token.lower()
        for token in TOKEN_RE.findall(text)
        if token.lower() not in STOP_WORDS
    ]


class TfidfVectorStore:
    """Tiny TF-IDF vector store for learning how retrieval works."""

    def __init__(self) -> None:
        self.chunks: list[Chunk] = []
        self.vocabulary: dict[str, int] = {}
        self.idf: list[float] = []
        self.vectors: list[list[float]] = []

    def build(self, chunks: list[Chunk]) -> None:
        self.chunks = chunks
        tokenized = [tokenize(chunk.text) for chunk in chunks]
        terms = sorted({token for tokens in tokenized for token in tokens})
        self.vocabulary = {term: index for index, term in enumerate(terms)}

        doc_count = len(chunks)
        doc_freq = Counter()
        for tokens in tokenized:
            doc_freq.update(set(tokens))

        self.idf = [
            math.log((1 + doc_count) / (1 + doc_freq[term])) + 1
            for term in terms
        ]
        self.vectors = [self._vectorize_tokens(tokens) for tokens in tokenized]

    def search(self, query: str, top_k: int = 4) -> list[SearchResult]:
        query_vector = self._vectorize_tokens(tokenize(query))
        scored = [
            SearchResult(chunk=chunk, score=_cosine_similarity(query_vector, vector))
            for chunk, vector in zip(self.chunks, self.vectors)
        ]
        scored.sort(key=lambda result: result.score, reverse=True)
        return [result for result in scored[:top_k] if result.score > 0]

    def save(self, path: str | Path) -> None:
        payload = {
            "chunks": [chunk.__dict__ for chunk in self.chunks],
            "vocabulary": self.vocabulary,
            "idf": self.idf,
            "vectors": self.vectors,
        }
        Path(path).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "TfidfVectorStore":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        store = cls()
        store.chunks = [Chunk(**chunk) for chunk in payload["chunks"]]
        store.vocabulary = {term: int(index) for term, index in payload["vocabulary"].items()}
        store.idf = [float(value) for value in payload["idf"]]
        store.vectors = [[float(value) for value in vector] for vector in payload["vectors"]]
        return store

    def _vectorize_tokens(self, tokens: list[str]) -> list[float]:
        vector = [0.0] * len(self.vocabulary)
        if not tokens:
            return vector
        counts = Counter(tokens)
        total = len(tokens)
        for token, count in counts.items():
            index = self.vocabulary.get(token)
            if index is not None:
                vector[index] = (count / total) * self.idf[index]
        return vector


def _cosine_similarity(left: list[float], right: list[float]) -> float:
    dot = sum(a * b for a, b in zip(left, right))
    left_norm = math.sqrt(sum(value * value for value in left))
    right_norm = math.sqrt(sum(value * value for value in right))
    if left_norm == 0 or right_norm == 0:
        return 0.0
    return dot / (left_norm * right_norm)
