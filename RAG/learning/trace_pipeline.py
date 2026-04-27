import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rag.loader import load_documents
from rag.evidence import format_evidence
from rag.prompting import build_rag_messages
from rag.splitter import split_document
from rag.vector_store import TfidfVectorStore


def trace_pipeline(
    question: str,
    data_dir: str = "data",
    chunk_size: int = 500,
    overlap: int = 80,
    top_k: int = 3,
) -> str:
    lines: list[str] = []

    documents = load_documents(data_dir)
    lines.append("STEP 1 读取资料")
    lines.append(f"- 输入目录: {data_dir}")
    lines.append(f"- 读到文件数: {len(documents)}")
    for source, text in documents:
        preview = " ".join(text.split())[:80]
        lines.append(f"- {source}: {len(text)} 字符，预览: {preview}")

    chunks = []
    for source, text in documents:
        chunks.extend(split_document(source, text, chunk_size=chunk_size, overlap=overlap))
    lines.append("")
    lines.append("STEP 2 文本切块")
    lines.append(f"- chunk_size={chunk_size}, overlap={overlap}")
    lines.append(f"- 得到文本块数: {len(chunks)}")
    for chunk in chunks[:3]:
        lines.append(f"- {chunk.source}#{chunk.chunk_id}: {chunk.text[:90]}")

    store = TfidfVectorStore()
    store.build(chunks)
    lines.append("")
    lines.append("STEP 3 构建 TF-IDF 索引")
    lines.append(f"- 词表大小: {len(store.vocabulary)}")
    lines.append(f"- 向量条数: {len(store.vectors)}")
    if store.vectors:
        lines.append(f"- 每条向量维度: {len(store.vectors[0])}")
    sample_terms = list(store.vocabulary.keys())[:12]
    lines.append(f"- 词表示例: {', '.join(sample_terms)}")

    results = store.search(question, top_k=top_k)
    lines.append("")
    lines.append("STEP 4 检索证据")
    lines.append(f"- 用户问题: {question}")
    lines.append("- 检索结果按相似度从高到低排列")
    lines.append(format_evidence(results, preview_chars=120))

    messages = build_rag_messages(question, results)
    lines.append("")
    lines.append("STEP 5 拼 RAG Prompt")
    lines.append("- system message 告诉模型只能根据资料回答")
    lines.append("- user message 包含检索到的证据和原始问题")
    lines.append(messages[0]["content"])
    lines.append(messages[1]["content"][:700])

    lines.append("")
    lines.append("STEP 6 DeepSeek 生成回答")
    lines.append("- 这一步才调用大模型。DeepSeek 不找资料，只阅读上面的证据并组织答案。")
    lines.append("- 如果你运行 ask.py 并配置了 DEEPSEEK_API_KEY，就会真正得到模型回答。")

    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="展示 RAG 从资料到 prompt 的完整中间过程")
    parser.add_argument("question", nargs="?", default="RAG 是什么？", help="要追踪的问题")
    parser.add_argument("--data-dir", default="data", help="资料目录")
    parser.add_argument("--chunk-size", type=int, default=500, help="切块大小")
    parser.add_argument("--overlap", type=int, default=80, help="切块重叠")
    parser.add_argument("--top-k", type=int, default=3, help="展示几个检索结果")
    args = parser.parse_args()

    print(
        trace_pipeline(
            args.question,
            data_dir=args.data_dir,
            chunk_size=args.chunk_size,
            overlap=args.overlap,
            top_k=args.top_k,
        )
    )


if __name__ == "__main__":
    main()
