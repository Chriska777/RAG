import argparse
from pathlib import Path

from rag.loader import load_documents
from rag.splitter import split_document
from rag.vector_store import TfidfVectorStore


def main() -> None:
    parser = argparse.ArgumentParser(description="构建本地 RAG 检索索引")
    parser.add_argument("--data-dir", default="data", help="资料目录，默认 data")
    parser.add_argument("--index-path", default="data/index.json", help="索引保存路径")
    parser.add_argument("--chunk-size", type=int, default=500, help="每个文本块的大致字符数")
    parser.add_argument("--overlap", type=int, default=80, help="相邻文本块重叠字符数")
    args = parser.parse_args()

    documents = load_documents(args.data_dir)
    chunks = []
    for source, text in documents:
        chunks.extend(split_document(source, text, args.chunk_size, args.overlap))

    if not chunks:
        raise SystemExit("没有读到可索引的资料。请把 .md/.txt/.pdf 放进 data/ 目录。")

    store = TfidfVectorStore()
    store.build(chunks)
    Path(args.index_path).parent.mkdir(parents=True, exist_ok=True)
    store.save(args.index_path)

    print(f"已读取 {len(documents)} 个文件，切成 {len(chunks)} 个文本块。")
    print(f"索引已保存到 {args.index_path}")


if __name__ == "__main__":
    main()

