from rag.types import Chunk


def split_document(source: str, text: str, chunk_size: int = 500, overlap: int = 80) -> list[Chunk]:
    """Split text into chunks while preserving paragraph boundaries when possible."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be >= 0 and smaller than chunk_size")

    paragraphs = _paragraphs(text)
    if not paragraphs:
        return []

    raw_chunks = _group_paragraphs(paragraphs, chunk_size, overlap)
    return [
        Chunk(source=source, chunk_id=index, text=chunk)
        for index, chunk in enumerate(raw_chunks)
    ]


def _paragraphs(text: str) -> list[str]:
    blocks = text.replace("\r\n", "\n").split("\n\n")
    return [" ".join(block.split()) for block in blocks if block.strip()]


def _group_paragraphs(paragraphs: list[str], chunk_size: int, overlap: int) -> list[str]:
    chunks: list[str] = []
    current = ""

    for paragraph in paragraphs:
        if len(paragraph) > chunk_size:
            if current:
                chunks.append(current)
                current = ""
            chunks.extend(_split_long_text(paragraph, chunk_size, overlap))
            continue

        candidate = paragraph if not current else f"{current}\n\n{paragraph}"
        if len(candidate) <= chunk_size:
            current = candidate
        else:
            chunks.append(current)
            current = _tail(current, overlap, paragraph)

    if current:
        chunks.append(current)
    return chunks


def _split_long_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        chunks.append(text[start:end])
        if end == len(text):
            break
        start = end - overlap
    return chunks


def _tail(previous: str, overlap: int, next_paragraph: str) -> str:
    if overlap == 0:
        return next_paragraph
    return f"{previous[-overlap:]}\n\n{next_paragraph}"
