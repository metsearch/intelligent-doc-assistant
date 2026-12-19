# Intelligent Doc Assistant

A retrieval-augmented generation (RAG) assistant that answers questions about PDF documents and cites its sources.

## Pipeline

1. **Ingestion**: PDF loading (PyMuPDF), token-aware chunking.
2. **Embeddings**: [BGE-M3](https://huggingface.co/BAAI/bge-m3), which produces dense, sparse and ColBERT vectors in one pass, stored as named vectors in Qdrant.
3. **Retrieval**: dense, sparse, ColBERT, hybrid (dense + sparse) and triple hybrid (all three, fused).
4. **Reranking**: Cohere Rerank API (`rerank-v5.0-fast`). A local `bge-reranker-v2-m3` is kept for experiments.
5. **Generation**: OpenAI (`gpt-4o-mini`) through LangChain, with token streaming.

## Setup

```bash
uv sync
docker compose up -d          # Qdrant on localhost:6333
cp .env.example .env          # then fill in OPENAI_API_KEY and COHERE_API_KEY
```

```bash
uv run python -m scripts.ingest_document        # index data/articles/ml.pdf
uv run python -m scripts.test_rag_generation    # ask a question, stream the answer
```

## Retrieval evaluation

30 hand-labelled questions over a machine-learning textbook, retrieval depth 20.

| Retriever | Hit Rate@5 | P@5 | Recall@10 | MRR@10 | NDCG@10 | Latency / query |
|---|---|---|---|---|---|---|
| dense | **1.000** | 0.560 | **0.696** | 0.967 | 0.732 | 972 ms |
| sparse | 0.933 | 0.480 | 0.634 | 0.843 | 0.658 | 1051 ms |
| colbert | **1.000** | 0.553 | 0.675 | **0.983** | 0.725 | 3581 ms |
| hybrid (dense + sparse) | **1.000** | 0.553 | 0.680 | 0.933 | 0.721 | **884 ms** |
| triple hybrid | **1.000** | **0.567** | 0.675 | **0.983** | **0.739** | 3620 ms |

Dense, hybrid and triple hybrid significantly beat sparse on every ranking metric (paired t-test, p < 0.05); ColBERT does so on MRR, MAP and NDCG. No difference between dense, colbert, hybrid and triple hybrid is significant on this set. Dense retrieval gives nearly the best quality for a quarter of the ColBERT latency, which makes it the default.

Reproduce (reports are written to `reports/retrieval/<timestamp>/`, which is not tracked):

```bash
uv run python -m app.evaluation.metrics.compare_retrievers
```

## Tests

```bash
uv run pytest
```
