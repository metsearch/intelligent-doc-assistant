"""Measure the effect of a cross-encoder reranker on dense retrieval.

Both runs use the same candidates: dense top RETRIEVAL_DEPTH, filtered on
SOURCE_FILTER inside Qdrant. The reranked run reorders those candidates with
bge-reranker-v2-m3. Lists are kept at full depth so @5 and @10 metrics are
both meaningful (the LLM context is the top FINAL_DEPTH).

Usage:
    uv run python -m scripts.experiment_reranking
"""

import logging
import time

from ranx import Run, compare

from app.core.logging import setup_logging
from app.embeddings.model import EmbeddingModel
from app.evaluation.dataset import load_qrels, load_questions, validate_dataset
from app.evaluation.metrics.evaluate_retriever import (
    METRICS,
    evaluate_run,
    rank_scores,
)
from app.reranking.model import RerankerModel
from app.reranking.service import RerankingService
from app.retrieval.dense import DenseRetriever
from app.vectorstore.client import create_qdrant_client
from app.vectorstore.collections import CollectionName
from app.vectorstore.repository import VectorRepository

logger = logging.getLogger(__name__)

RETRIEVAL_DEPTH = 20
FINAL_DEPTH = 5
SOURCE_FILTER: str | None = "ml.pdf"


def mean_ms(values: list[float]) -> float:
    return sum(values) / len(values) * 1000 if values else 0.0


def main() -> None:
    setup_logging()

    validate_dataset()
    questions = load_questions()
    qrels = load_qrels()

    embedding_model = EmbeddingModel(use_fp16=False)
    reranking_service = RerankingService(
        reranker_model=RerankerModel(use_fp16=False),
        batch_size=16,
        max_length=512,
    )

    client = create_qdrant_client()

    dense_run: dict[str, dict[str, float]] = {}
    reranked_run: dict[str, dict[str, float]] = {}
    dense_latencies: list[float] = []
    rerank_latencies: list[float] = []

    try:
        dense_retriever = DenseRetriever(
            embedding_model=embedding_model,
            vector_repository=VectorRepository(
                client=client,
                collection_name=CollectionName.ML_ARTICLES.value,
            ),
        )

        for item in questions:
            query_id, query = item["query_id"], item["question"]

            start = time.perf_counter()
            candidates = dense_retriever.search(
                query=query,
                limit=RETRIEVAL_DEPTH,
                source=SOURCE_FILTER,
            )
            dense_latencies.append(time.perf_counter() - start)

            start = time.perf_counter()
            # Keep every candidate (top_k=None): only the order changes.
            reranked = reranking_service.rerank(query=query, chunks=candidates)
            rerank_latencies.append(time.perf_counter() - start)

            dense_run[query_id] = rank_scores(candidates)
            reranked_run[query_id] = rank_scores(reranked)

            logger.info("%s: %d candidates reranked", query_id, len(candidates))
    finally:
        client.close()

    runs = [
        Run(dense_run, name="dense"),
        Run(reranked_run, name="dense+rerank"),
    ]

    comparison = compare(
        qrels=qrels,
        runs=runs,
        metrics=METRICS,
        max_p=0.05,
        stat_test="student",
        make_comparable=True,
    )

    # Per-query view: which questions the reranker helps or hurts.
    _, dense_per_query = evaluate_run(runs[0], qrels)
    _, reranked_per_query = evaluate_run(runs[1], qrels)
    deltas = sorted(
        (
            reranked_per_query[q]["ndcg@10"] - dense_per_query[q]["ndcg@10"],
            q,
        )
        for q in dense_per_query
    )
    question_text = {item["query_id"]: item["question"] for item in questions}

    print("\n========== RERANKING EVALUATION ==========")
    print(
        f"Candidates: dense top {RETRIEVAL_DEPTH} (source={SOURCE_FILTER}) | "
        f"LLM context: top {FINAL_DEPTH}"
    )
    print("Superscripts = significantly better than that run "
          "(paired Student t-test, p < 0.05)\n")
    print(comparison)

    print("\n========== LATENCY (mean per query) ==========")
    print(f"Dense search (incl. query encoding): {mean_ms(dense_latencies):8.0f} ms")
    print(f"Reranking {RETRIEVAL_DEPTH} candidates:          {mean_ms(rerank_latencies):8.0f} ms")
    print(
        "Dense + rerank total:                "
        f"{mean_ms(dense_latencies) + mean_ms(rerank_latencies):8.0f} ms"
    )

    print("\n========== nDCG@10 CHANGE PER QUERY (rerank - dense) ==========")
    improved = sum(1 for d, _ in deltas if d > 1e-9)
    hurt = sum(1 for d, _ in deltas if d < -1e-9)
    print(f"Improved: {improved} | Unchanged: {len(deltas) - improved - hurt} | Hurt: {hurt}")
    for delta, query_id in deltas[:3] + deltas[-3:]:
        print(f"{delta:+.3f}  {query_id}: {question_text[query_id]}")


if __name__ == "__main__":
    main()
