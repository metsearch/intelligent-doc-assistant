import logging
import time
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass, field

from ranx import Qrels, Run, evaluate

from app.retrieval.schemas import RetrievedChunk

logger = logging.getLogger(__name__)


# hit_rate@5   -> does the LLM context contain at least one relevant chunk?
# precision@5  -> how much of the context is noise? (capped when a query has <5 relevant chunks)
# r-precision  -> precision at R = number of relevant chunks (comparable across queries)
# recall@k     -> share of the relevant chunks retrieved
# mrr@10       -> rank of the first relevant chunk
# map@10       -> all relevant chunks, ranked high (binary relevance)
# ndcg@10      -> like MAP, but uses graded relevance (2 > 1)
METRICS: list[str] = [
    "hit_rate@5",
    "precision@5",
    "r-precision",
    "recall@5",
    "recall@10",
    "mrr@10",
    "map@10",
    "ndcg@10",
]

# Depth of each retrieved list. Must be >= the largest cutoff in METRICS
# and >= the largest number of relevant chunks for a query (for r-precision).
DEFAULT_RETRIEVAL_DEPTH = 20

SearchFn = Callable[[str, int], list[RetrievedChunk]]


@dataclass
class RetrieverEvaluation:
    name: str
    run: Run
    scores: dict[str, float]
    per_query: dict[str, dict[str, float]] = field(default_factory=dict)
    mean_latency_ms: float = 0.0


def rank_scores(chunks: list[RetrievedChunk]) -> dict[str, float]:
    """Convert an ordered list of chunks into {chunk_id: score} for ranx.

    Uses the rank, not the raw score: scores from different retrievers
    (cosine, sparse dot product, RRF, cross-encoder logits) are not on the
    same scale, and a rank-based score keeps the exact list order in ranx.
    Duplicate chunk IDs keep their best (first) rank.
    """

    ranked: dict[str, float] = {}
    for rank, chunk in enumerate(chunks):
        ranked.setdefault(chunk.id, float(len(chunks) - rank))
    return ranked


def build_run(
    name: str,
    search: SearchFn,
    questions: list[dict],
    depth: int = DEFAULT_RETRIEVAL_DEPTH,
) -> tuple[Run, float]:
    """Run every question through a retriever and build a ranx Run.

    Returns the run and the mean search latency in milliseconds.
    """

    run_dict: dict[str, dict[str, float]] = {}
    latencies: list[float] = []

    for item in questions:
        query_id = item["query_id"]

        start = time.perf_counter()
        chunks = search(item["question"], depth)
        latencies.append((time.perf_counter() - start) * 1000)

        ranked = rank_scores(chunks)

        if not ranked:
            logger.warning("[%s] No results for %s", name, query_id)

        run_dict[query_id] = ranked

    run = Run(run_dict, name=name)
    mean_latency = sum(latencies) / len(latencies) if latencies else 0.0

    return run, mean_latency


def evaluate_run(
    run: Run,
    qrels: Qrels,
    metrics: list[str] = METRICS,
) -> tuple[dict[str, float], dict[str, dict[str, float]]]:
    """Return mean scores and per-query scores ({query_id: {metric: score}})."""

    means = evaluate(qrels, run, metrics, make_comparable=True)
    means = {metric: float(value) for metric, value in means.items()}

    per_query: dict[str, dict[str, float]] = defaultdict(dict)
    for metric in metrics:
        for query_id, value in run.scores[metric].items():
            per_query[query_id][metric] = float(value)

    return means, dict(per_query)


def evaluate_retriever(
    name: str,
    search: SearchFn,
    questions: list[dict],
    qrels: Qrels,
    metrics: list[str] = METRICS,
    depth: int = DEFAULT_RETRIEVAL_DEPTH,
) -> RetrieverEvaluation:
    logger.info("Evaluating retriever: %s", name)

    run, latency = build_run(name, search, questions, depth)
    scores, per_query = evaluate_run(run, qrels, metrics)

    logger.info(
        "[%s] %s | latency=%.0f ms",
        name,
        " ".join(f"{m}={v:.3f}" for m, v in scores.items()),
        latency,
    )

    return RetrieverEvaluation(
        name=name,
        run=run,
        scores=scores,
        per_query=per_query,
        mean_latency_ms=latency,
    )


def breakdown_by(
    evaluation: RetrieverEvaluation,
    questions: list[dict],
    key: str,
    metrics: list[str] = METRICS,
) -> dict[str, dict[str, float]]:
    """Average per-query scores by a question attribute (difficulty, category...)."""

    groups: dict[str, list[str]] = defaultdict(list)
    for item in questions:
        groups[str(item.get(key, "unknown"))].append(item["query_id"])

    result: dict[str, dict[str, float]] = {}
    for group, query_ids in sorted(groups.items()):
        scored = [evaluation.per_query[q] for q in query_ids if q in evaluation.per_query]
        if not scored:
            continue
        result[group] = {
            metric: sum(s[metric] for s in scored) / len(scored)
            for metric in metrics
        }
        result[group]["n"] = len(scored)

    return result
