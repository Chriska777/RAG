import tempfile
import unittest
from pathlib import Path

from rag.config import load_model_config
from rag.deepseek_client import DeepSeekClient
from rag.embedding_store import EmbeddingVectorStore
from rag.evidence import format_evidence
from rag.prompting import build_rag_messages
from rag.splitter import split_document
from rag.vector_store import TfidfVectorStore, tokenize


class StaticEmbeddingModel:
    def embed(self, texts: list[str]) -> list[list[float]]:
        vectors = []
        for text in texts:
            lower = text.lower()
            vectors.append([
                1.0 if "rag" in lower or "检索" in lower else 0.0,
                1.0 if "sql" in lower or "数据库" in lower else 0.0,
            ])
        return vectors


class RagCoreTests(unittest.TestCase):
    def test_split_document_keeps_source_and_chunk_order(self):
        text = "第一段介绍数据库系统。第二段介绍关系模型。第三段介绍 SQL 查询。"

        chunks = split_document("db.md", text, chunk_size=18, overlap=4)

        self.assertGreaterEqual(len(chunks), 2)
        self.assertEqual(chunks[0].source, "db.md")
        self.assertEqual(chunks[0].chunk_id, 0)
        self.assertEqual(chunks[1].chunk_id, 1)
        self.assertIn("数据库", chunks[0].text)

    def test_split_document_prefers_paragraph_boundaries(self):
        text = (
            "第一段介绍 RAG 的定义，它强调先检索资料再生成回答。\n\n"
            "第二段介绍数据库系统，重点是表、SQL 查询和关系模型。"
        )

        chunks = split_document("notes.md", text, chunk_size=45, overlap=10)

        self.assertEqual(len(chunks), 2)
        self.assertIn("RAG 的定义", chunks[0].text)
        self.assertNotIn("第二段介绍数据库系统", chunks[0].text)
        self.assertIn("第二段介绍数据库系统", chunks[1].text)

    def test_vector_store_retrieves_most_relevant_chunk(self):
        chunks = [
            split_document("math.md", "群同态保持代数结构，核和像用于描述映射性质。", 40, 0)[0],
            split_document("db.md", "关系数据库使用表组织数据，SQL 可以进行查询和连接。", 40, 0)[0],
        ]
        store = TfidfVectorStore()
        store.build(chunks)

        results = store.search("数据库里面 SQL 查询是什么", top_k=1)

        self.assertEqual(results[0].chunk.source, "db.md")
        self.assertGreater(results[0].score, 0)

    def test_tokenize_filters_common_stop_words_but_keeps_keywords(self):
        tokens = tokenize("RAG 是什么？它的优点是减少幻觉和使用外部资料。")

        self.assertIn("rag", tokens)
        self.assertIn("幻", tokens)
        self.assertIn("觉", tokens)
        self.assertNotIn("是", tokens)
        self.assertNotIn("的", tokens)
        self.assertNotIn("什", tokens)
        self.assertNotIn("么", tokens)
        self.assertNotIn("和", tokens)

    def test_embedding_store_uses_injected_embedding_model(self):
        chunks = [
            split_document("rag.md", "RAG 使用检索资料回答问题。", 80, 0)[0],
            split_document("db.md", "SQL 可以查询关系数据库中的表。", 80, 0)[0],
        ]
        store = EmbeddingVectorStore(StaticEmbeddingModel())
        store.build(chunks)

        results = store.search("RAG 检索", top_k=1)

        self.assertEqual(results[0].chunk.source, "rag.md")
        self.assertGreater(results[0].score, 0)

    def test_build_rag_messages_includes_context_and_citation_rule(self):
        chunks = split_document("db.md", "关系模型用二维表表示数据。", 40, 0)

        messages = build_rag_messages("关系模型是什么？", chunks)

        joined = "\n".join(message["content"] for message in messages)
        self.assertIn("只根据给定资料回答", joined)
        self.assertIn("[来源: db.md#0]", joined)
        self.assertIn("关系模型是什么？", joined)

    def test_format_evidence_shows_rank_score_source_and_preview(self):
        chunks = split_document("rag.md", "RAG 可以让模型使用外部资料并减少幻觉。", 80, 0)
        store = TfidfVectorStore()
        store.build(chunks)
        results = store.search("RAG 有什么优点？", top_k=1)

        output = format_evidence(results, preview_chars=18)

        self.assertIn("[1]", output)
        self.assertIn("score=", output)
        self.assertIn("rag.md#0", output)
        self.assertIn("原文片段：", output)
        self.assertIn("RAG 可以让模型", output)

    def test_load_model_config_reads_json_file(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            config_path = Path(tmpdir) / "config.json"
            config_path.write_text(
                '{"deepseek": {"api_key": "sk-test", "base_url": "https://example.test", "model": "deepseek-test"}}',
                encoding="utf-8",
            )

            config = load_model_config(config_path)

            self.assertEqual(config.api_key, "sk-test")
            self.assertEqual(config.base_url, "https://example.test")
            self.assertEqual(config.model, "deepseek-test")

    def test_deepseek_client_uses_config_file_and_allows_explicit_override(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            config_path = Path(tmpdir) / "config.json"
            config_path.write_text(
                '{"deepseek": {"api_key": "sk-from-config", "base_url": "https://example.test", "model": "deepseek-test"}}',
                encoding="utf-8",
            )

            client = DeepSeekClient(config_path=config_path, model="override-model")

            self.assertEqual(client.api_key, "sk-from-config")
            self.assertEqual(client.base_url, "https://example.test")
            self.assertEqual(client.model, "override-model")


if __name__ == "__main__":
    unittest.main()
