# Project Optimizations

This project includes several implementation choices aimed at making the RAG pipeline easier to inspect, safer to run locally, and more reliable for document-grounded question answering.

## 1. Paragraph-Aware Chunking

The first version of the splitter used fixed-length character windows. The current splitter prefers paragraph boundaries and only falls back to fixed-length slicing when a paragraph is too long.

Why it matters:

- Preserves more complete semantic units.
- Reduces the chance of splitting a useful explanation in the middle.
- Keeps overlap between chunks so boundary information is less likely to be lost.

Related module:

```text
rag/splitter.py
```

## 2. Stop-Word Filtering for TF-IDF Retrieval

The TF-IDF retriever filters common low-signal tokens such as `的`, `是`, `和`, `什么`. This keeps the vocabulary focused on topic-bearing terms.

Why it matters:

- Reduces noise in query and document vectors.
- Improves the usefulness of similarity scores for simple keyword-based retrieval.
- Keeps the retrieval implementation lightweight and easy to run locally.

Related module:

```text
rag/vector_store.py
```

## 3. Grounded Prompt Structure

The prompt requires the model to answer using retrieved context only, cite sources, state when the provided material is insufficient, and distinguish explicit evidence from reasonable inference.

Why it matters:

- Encourages grounded answers instead of open-ended generation.
- Makes answers easier to audit.
- Helps reduce unsupported claims when retrieval does not provide enough evidence.

Related module:

```text
rag/prompting.py
```

## 4. Ranked Evidence Display

The CLI can show retrieved evidence before generation, including rank, source, chunk id, similarity score, and text preview.

Why it matters:

- Makes retrieval behavior transparent.
- Helps diagnose whether a bad answer came from retrieval or generation.
- Provides source references for answer verification.

Related module:

```text
rag/evidence.py
```

## 5. Config File for Model Credentials

Model credentials are loaded from local `config.json`, with `config.example.json` committed as a safe template. The real config file is ignored by Git.

Why it matters:

- Keeps API keys out of source control.
- Makes model configuration explicit and easy to change.
- Supports fallback to environment variables for deployment flexibility.

Related modules:

```text
rag/config.py
rag/deepseek_client.py
```

## 6. Pluggable Embedding Retrieval Interface

The project keeps TF-IDF retrieval as the default lightweight retriever, while also providing an embedding-based retrieval interface.

Why it matters:

- Keeps the project runnable without heavy dependencies.
- Leaves a clean upgrade path to `sentence-transformers`, cloud embedding APIs, FAISS, or ChromaDB.
- Separates retrieval storage from the embedding model implementation.

Related module:

```text
rag/embedding_store.py
```

## 7. Separation Between Core Project and Learning Utilities

The main RAG application lives in the root scripts and `rag/` package. Walkthroughs and experiments are isolated under `learning/`.

Why it matters:

- Keeps the GitHub-facing project clean.
- Preserves optional materials for understanding and debugging.
- Avoids mixing exploratory scripts with the production-facing pipeline.

Related directory:

```text
learning/
```

