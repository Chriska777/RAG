from rag.types import SearchResult


def format_evidence(results: list[SearchResult], preview_chars: int = 220) -> str:
    lines: list[str] = []
    for rank, result in enumerate(results, start=1):
        chunk = result.chunk
        preview = _preview(chunk.text, preview_chars)
        lines.append(f"[{rank}] {chunk.source}#{chunk.chunk_id} | score={result.score:.3f}")
        lines.append(f"原文片段：{preview}")
    return "\n\n".join(lines)


def _preview(text: str, preview_chars: int) -> str:
    compact = " ".join(text.split())
    if len(compact) <= preview_chars:
        return compact
    return f"{compact[:preview_chars]}..."

