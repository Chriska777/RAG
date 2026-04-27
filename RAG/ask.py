import argparse
from pathlib import Path

from rag.deepseek_client import DeepSeekClient
from rag.env import load_env
from rag.evidence import format_evidence
from rag.prompting import build_rag_messages
from rag.vector_store import TfidfVectorStore


def main() -> None:
    parser = argparse.ArgumentParser(description="向本地知识库提问，并用 DeepSeek 生成回答")
    parser.add_argument("question", help="你的问题")
    parser.add_argument("--index-path", default="data/index.json", help="索引文件路径")
    parser.add_argument("--top-k", type=int, default=4, help="检索几个相关文本块")
    parser.add_argument("--show-context", action="store_true", help="显示检索到的原文片段")
    args = parser.parse_args()

    load_env()
    index_path = Path(args.index_path)
    if not index_path.exists():
        raise SystemExit("索引不存在。请先运行：python build_index.py")

    store = TfidfVectorStore.load(index_path)
    results = store.search(args.question, top_k=args.top_k)
    if not results:
        raise SystemExit("没有检索到相关资料。可以换个问法，或增加 data/ 里的资料。")

    if args.show_context:
        print("\n=== 检索到的证据 ===")
        print(format_evidence(results))

    messages = build_rag_messages(args.question, results)
    try:
        answer = DeepSeekClient().chat(messages)
    except RuntimeError as exc:
        raise SystemExit(str(exc)) from exc
    print("\n=== DeepSeek 回答 ===")
    print(answer)


if __name__ == "__main__":
    main()
