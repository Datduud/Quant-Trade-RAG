# Quant-Trade-RAG
A RAG project for information look up from two books Technical Analysis of the Financial Market and Quantitative Trading How to Build Your Own Algorithmic Trading Business

Everything runs locally: the books are split into sections and chunks, searched with hybrid search (vector + BM25, fused with Reciprocal Rank Fusion and reranked by a cross-encoder), and the question is answered by `qwen3:4b` through Ollama from the full text of the sections that were found. The chat remembers earlier exchanges between sessions.

The design chart is in `architecture/rag_architecture.html`. Open it in a browser; it needs an internet connection to load Mermaid, which draws the chart.

## Requirements

- Python 3.12
- [Ollama](https://ollama.com) running locally, with the model pulled: `ollama pull qwen3:4b`
- Your own copies of the two books as PDFs. They are not included in this repository. Put them in a `books` folder with these names:
  - `books/technical-analysis-of-the-financial-markets-9781101659199.pdf`
  - `books/Quantitative Trading How to Build Your Own Algorithmic Trading Business.pdf`

  The page ranges in `improved_digest.py` (`BOOKS`) are set for these editions. A different edition needs different ranges.

The embedding model and the cross-encoder are downloaded from Hugging Face the first time they are used.

## Setup and use

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt

python improved_digest.py
python rag_chat_hybrid_decompose.py
```

`improved_digest.py` builds the two databases, `chroma_db/` and `book_sections.db`. Run it once, and again whenever the ingestion code changes; it rebuilds both from scratch.

In the chat, type a question. Type `reset` to clear the chat memory, and `exit` or `quit` to stop.

## Files

Current system:

| File | What it does |
| --- | --- |
| `improved_digest.py` | Ingestion: reads the PDFs, cuts them into sections using the bookmark outline, chunks and embeds them into ChromaDB, and saves full section texts to `book_sections.db` |
| `rag_chat_hybrid_decompose.py` | The chat: run this to ask questions |
| `query_router.py` | Splits a question into search sub-queries with `qwen3:4b` |
| `hybrid_retrieval_decompose.py` | Hybrid search and reranking for each sub-query |
| `memory_manage.py` | Chat memory: the last 10 exchanges and a running summary, saved in `chat_memory/` |
| `architecture/rag_architecture.html` | Design chart and change log |
| `test_questions.json` | Test set: 21 questions with the sections each should retrieve; questions 19–21 are deliberately not covered by the books |
| `requirements.txt` | Python packages |

Earlier versions, outdated and not used by the current system. They are kept only to show how the project progressed:

| File | What it was |
| --- | --- |
| `rag_chat_simple_vector.py` | First chat: vector search only |
| `rag_chat_hybrid_search.py` + `hybrid_retrieval.py` | Second chat: hybrid search and reranking, without splitting the question into sub-queries |
| `data_ingest.py` + `semantic_chunking.py` | First ingestion: semantic chunking page by page, without chapters or sections |

Do not run `data_ingest.py` with the current system. It replaces the same ChromaDB collection that the current chat uses with chunks that have no chapter or section labels. If you run it by mistake, run `improved_digest.py` again.
