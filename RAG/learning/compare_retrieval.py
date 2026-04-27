import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rag.evidence import format_evidence
from rag.embedding_store import EmbeddingVectorStore
from rag.splitter import split_document
from rag.vector_store import TfidfVectorStore, tokenize


class ConceptEmbeddingModel:
    concepts = [
        ("rag", ["rag", "检索", "资料", "外部", "知识库"]),
        ("hallucination", ["幻觉", "胡说", "乱编", "编造", "瞎答"]),
        ("database", ["数据库", "sql", "表", "查询", "连接"]),
    ]

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [self._embed_one(text.lower()) for text in texts]

    def _embed_one(self, text: str) -> list[float]:
        vector: list[float] = []
        for _, aliases in self.concepts:
            score = sum(1.0 for alias in aliases if alias in text)
            vector.append(score)
        return vector


def compare_queries() -> str:
    chunks = [
        split_document("rag.md", "RAG 可以使用外部资料回答问题，并减少幻觉。", 80, 0)[0],
        split_document("db.md", "SQL 可以查询关系数据库中的表，并进行连接和排序。", 80, 0)[0],
    ]
    tfidf_store = TfidfVectorStore()
    tfidf_store.build(chunks)
    embedding_store = EmbeddingVectorStore(ConceptEmbeddingModel())
    embedding_store.build(chunks)

    literal_query = "RAG 如何减少幻觉？"
    synonym_query = "RAG 如何减少模型胡说？"

    lines = [
        "TF-IDF 检索对比实验",
        "",
        "资料 A: RAG 可以使用外部资料回答问题，并减少幻觉。",
        "资料 B: SQL 可以查询关系数据库中的表，并进行连接和排序。",
        "",
        f"同词问题: {literal_query}",
        f"分词结果: {tokenize(literal_query)}",
        "TF-IDF 结果:",
        format_evidence(tfidf_store.search(literal_query, top_k=2), preview_chars=90),
        "",
        f"近义问题: {synonym_query}",
        f"分词结果: {tokenize(synonym_query)}",
        "TF-IDF 结果:",
        format_evidence(tfidf_store.search(synonym_query, top_k=2), preview_chars=90),
        "",
        "教学 embedding 结果:",
        format_evidence(embedding_store.search(synonym_query, top_k=2), preview_chars=90),
        "",
        "结论: TF-IDF 主要看字面词是否重合。'减少幻觉' 能直接命中资料，"
        "但 '减少模型胡说' 和 '减少幻觉' 字面重合少，所以可能分数更低。"
        "真正的 embedding 检索会更擅长处理这种语义相近但用词不同的问题。",
    ]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="对比 TF-IDF 在同词和近义问题上的检索表现")
    parser.parse_args()
    print(compare_queries())


if __name__ == "__main__":
    main()
