import unittest

from learning.compare_retrieval import compare_queries
from learning.trace_pipeline import trace_pipeline


class LearningToolsTests(unittest.TestCase):
    def test_trace_pipeline_explains_intermediate_outputs(self):
        output = trace_pipeline("RAG 是什么？", data_dir="data", chunk_size=500, overlap=80, top_k=2)

        self.assertIn("STEP 1 读取资料", output)
        self.assertIn("STEP 2 文本切块", output)
        self.assertIn("STEP 3 构建 TF-IDF 索引", output)
        self.assertIn("STEP 4 检索证据", output)
        self.assertIn("STEP 5 拼 RAG Prompt", output)
        self.assertIn("DeepSeek", output)

    def test_compare_queries_exposes_tfidf_literal_matching_limit(self):
        output = compare_queries()

        self.assertIn("TF-IDF 检索对比实验", output)
        self.assertIn("同词问题", output)
        self.assertIn("近义问题", output)
        self.assertIn("减少幻觉", output)
        self.assertIn("减少模型胡说", output)
        self.assertIn("结论", output)


if __name__ == "__main__":
    unittest.main()
