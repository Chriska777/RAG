from rag.types import Chunk, SearchResult


def build_rag_messages(question: str, evidence: list[Chunk | SearchResult]) -> list[dict[str, str]]:
    chunks = [
        item.chunk if isinstance(item, SearchResult) else item
        for item in evidence
    ]
    context = "\n\n".join(
        f"[来源: {chunk.source}#{chunk.chunk_id}]\n{chunk.text}"
        for chunk in chunks
    )
    system_prompt = (
        "你是一个学习资料问答助手。只根据给定资料回答，不能编造资料外的信息。\n"
        "请按以下结构回答：\n"
        "1. 直接答案：用 1-3 句话先回答用户问题，并在关键结论后标注来源。\n"
        "2. 依据：列出支持答案的资料片段来源，说明每个来源支持了什么。\n"
        "3. 资料不足：如果给定资料无法回答，明确说“资料中没有找到明确答案”。\n"
        "如果需要推断，必须区分“资料明确说明”和“合理推断”。"
    )
    user_prompt = f"资料上下文：\n{context}\n\n用户问题：{question}"
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
