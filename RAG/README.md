# RAG Study Assistant

A local knowledge-base question answering project built around Retrieval-Augmented Generation (RAG). It indexes Markdown, TXT, and PDF files, retrieves relevant passages for a user question, and sends the retrieved context to a DeepSeek-compatible chat model.

## Features

- Load Markdown, TXT, and PDF documents from `data/`
- Split long documents into overlapping, source-aware chunks
- Build a local TF-IDF retrieval index
- Retrieve ranked evidence with source references and similarity scores
- Generate grounded answers through DeepSeek's OpenAI-compatible API
- Keep model credentials in local `config.json`
- Provide an embedding-based retrieval interface for future model upgrades

## Project Structure

```text
rag-study-assistant/
├─ ask.py                  # Ask questions against the local index
├─ build_index.py          # Build data/index.json from documents in data/
├─ config.example.json     # Safe configuration template
├─ data/                   # Local documents
├─ rag/                    # Core RAG modules
├─ tests/                  # Unit tests
└─ learning/               # Optional learning notes and experiments
```

## Quick Start

Install dependencies:

```powershell
pip install -r requirements.txt
```

Create local model config:

```powershell
Copy-Item config.example.json config.json
```

Edit `config.json` and set your DeepSeek API key:

```json
{
  "deepseek": {
    "api_key": "sk-your-key",
    "base_url": "https://api.deepseek.com",
    "model": "deepseek-v4-flash"
  }
}
```

Build the local index:

```powershell
python build_index.py
```

Ask a question:

```powershell
python ask.py "RAG 是什么？" --show-context
```

## Configuration

`config.json` is ignored by Git and should contain local credentials only. `config.example.json` is safe to commit.

The runtime reads config in this order:

1. Explicit arguments passed in code
2. `config.json`
3. Environment variables
4. Built-in defaults for `base_url` and `model`

## Core Modules

- `rag/loader.py`: document loading
- `rag/splitter.py`: paragraph-aware chunking with overlap
- `rag/vector_store.py`: TF-IDF retrieval
- `rag/embedding_store.py`: embedding retrieval interface
- `rag/evidence.py`: ranked evidence formatting
- `rag/prompting.py`: grounded answer prompt construction
- `rag/deepseek_client.py`: DeepSeek chat API client
- `rag/config.py`: model configuration loading

## Optimizations

See [PROJECT_OPTIMIZATIONS.md](PROJECT_OPTIMIZATIONS.md) for the main engineering improvements in chunking, retrieval, prompting, evidence display, configuration, and project organization.

## Tests

Run all tests:

```powershell
python -m unittest discover -s tests -v
```

## Optional Learning Materials

The `learning/` directory contains walkthrough notes and small retrieval experiments used to explain the implementation. They are not required for running the main project.
