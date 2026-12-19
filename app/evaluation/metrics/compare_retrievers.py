"""Compare all retrievers on the evaluation dataset.

Usage:
    uv run python -m app.evaluation.metrics.compare_retrievers
    uv run python -m app.evaluation.metrics.compare_retrievers --retrievers dense hybrid
"""

import argparse
import json
import logging
from datetime import datetime
from pathlib import Path

from ranx import compare

from app.core.logging import setup_logging
from app.embeddings.model import EmbeddingModel
from app.evaluation.dataset import load_qrels, load_questions, validate_dataset
from app.evaluation.metrics.evaluate_retriever import (
    DEFAULT_RETRIEVAL_DEPTH,
    METRICS,
    RetrieverEvaluation,
    SearchFn,
    breakdown_by,
    evaluate_retriever,
)
from app.retrieval.colbert import ColBERTRetriever
from app.retrieval.dense import DenseRetriever
from app.retrieval.hybrid import HybridRetriever
from app.retrieval.sparse import SparseRetriever
from app.retrieval.triple_hybrid import TripleHybridRetriever
from app.vectorstore.client import create_qdrant_client
from app.vectorstore.collections import CollectionName
from app.vectorstore.repository import VectorRepository

logger = logging.getLogger(__name__)

RETRIEVER_NAMES = ["dense", "sparse", "colbert", "hybrid", "triple_hybrid"]


def build_retrievers(
    embedding_model: EmbeddingModel,
    repository: VectorRepository,
    names: list[str],
    prefetch_limit: int,
) -> dict[str, SearchFn]:
    dense = DenseRetriever(embedding_model, repository)
    sparse = SparseRetriever(embedding_model, repository)
    colbert = ColBERTRetriever(embedding_model, repository)
    hybrid = HybridRetriever(embedding_model, repository)
    triple = TripleHybridRetriever(embedding_model, repository)

    # prefetch_limit must be >= the requested depth, otherwise the fused
    # list would be shorter than the other retrievers' lists.
    available: dict[str, SearchFn] = {
        "dense": lambda q, k: dense.search(q, limit=k),
        "sparse": lambda q, k: sparse.search(q, limit=k),
        "colbert": lambda q, k: colbert.search(q, limit=k),
        "hybrid": lambda q, k: hybrid.search(
            q, limit=k, prefetch_limit=max(prefetch_limit, k)
        ),
        "triple_hybrid": lambda q, k: triple.search(
            q, limit=k, prefetch_limit=max(prefetch_limit, k)
        ),
    }

    return {name: available[name] for name in names}


def format_table(rows: dict[str, dict[str, float]], columns: list[str]) -> str:
    first_width = max([0] + [len(name) for name in rows]) + 2
    widths = {c: max(8, len(c)) + 2 for c in columns}
    header = "".ljust(first_width) + "".join(c.rjust(widths[c]) for c in columns)
    lines = [header, "-" * len(header)]
    for name, values in rows.items():
        cells = []
        for column in columns:
            value = values.get(column)
            if value is None:
                text = ""
            elif column == "n":
                text = str(int(value))
            else:
                text = f"{value:.3f}"
            cells.append(text.rjust(widths[column]))
        lines.append(name.ljust(first_width) + "".join(cells))
    return "\n".join(lines)


def build_report(
    evaluations: list[RetrieverEvaluation],
    questions: list[dict],
    comparison: object,
    depth: int,
) -> str:
    sections = [
        "RETRIEVER COMPARISON",
        f"Date: {datetime.now():%Y-%m-%d %H:%M}",
        f"Questions: {len(questions)} | retrieval depth: {depth}",
        "",
        "== Mean scores (superscripts = significantly better than the run "
        "with that letter, paired Student t-test, p < 0.05) ==",
        str(comparison),
        "",
        "== Mean latency per query (includes query encoding) ==",
        "\n".join(
            f"{e.name:<15}{e.mean_latency_ms:>8.0f} ms" for e in evaluations
        ),
    ]

    for key in ("difficulty", "category"):
        for metric in ("hit_rate@5", "ndcg@10"):
            rows = {}
            groups: set[str] = set()
            per_retriever = {e.name: breakdown_by(e, questions, key) for e in evaluations}
            for scores in per_retriever.values():
                groups.update(scores)
            for group in sorted(groups):
                rows[group] = {
                    name: scores[group][metric]
                    for name, scores in per_retriever.items()
                    if group in scores
                }
                rows[group]["n"] = next(
                    scores[group]["n"] for scores in per_retriever.values() if group in scores
                )
            sections += [
                "",
                f"== {metric} by {key} ==",
                format_table(rows, [e.name for e in evaluations] + ["n"]),
            ]

    # Queries where every retriever misses the top 5: either a hard question
    # or a qrels problem. Worth inspecting by hand.
    missed_by_all = [
        item["query_id"]
        for item in questions
        if all(
            e.per_query.get(item["query_id"], {}).get("hit_rate@5", 0.0) == 0.0
            for e in evaluations
        )
    ]
    sections += [
        "",
        "== Queries with no relevant chunk in the top 5 for ANY retriever ==",
        "\n".join(
            f"{q['query_id']}: {q['question']}"
            for q in questions
            if q["query_id"] in missed_by_all
        )
        or "(none)",
    ]

    return "\n".join(sections)


def save_outputs(
    output_dir: Path,
    evaluations: list[RetrieverEvaluation],
    report: str,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    (output_dir / "report.txt").write_text(report, encoding="utf-8")

    summary = {
        e.name: {**e.scores, "mean_latency_ms": e.mean_latency_ms}
        for e in evaluations
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    per_query = {e.name: e.per_query for e in evaluations}
    (output_dir / "per_query.json").write_text(
        json.dumps(per_query, indent=2), encoding="utf-8"
    )

    runs_dir = output_dir / "runs"
    runs_dir.mkdir(exist_ok=True)
    for e in evaluations:
        e.run.save(str(runs_dir / f"{e.name}.json"))

    logger.info("Results saved to %s", output_dir)


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare retrievers with ranx.")
    parser.add_argument(
        "--retrievers",
        nargs="+",
        choices=RETRIEVER_NAMES,
        default=RETRIEVER_NAMES,
    )
    parser.add_argument("--depth", type=int, default=DEFAULT_RETRIEVAL_DEPTH)
    parser.add_argument("--prefetch-limit", type=int, default=50)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("reports/retrieval") / datetime.now().strftime("%Y%m%d_%H%M%S"),
    )
    args = parser.parse_args()

    setup_logging()

    validate_dataset()
    questions = load_questions()
    qrels = load_qrels()

    embedding_model = EmbeddingModel()
    client = create_qdrant_client()

    try:
        repository = VectorRepository(
            client=client,
            collection_name=CollectionName.ML_ARTICLES.value,
        )
        retrievers = build_retrievers(
            embedding_model, repository, args.retrievers, args.prefetch_limit
        )

        evaluations = [
            evaluate_retriever(name, search, questions, qrels, depth=args.depth)
            for name, search in retrievers.items()
        ]
    finally:
        client.close()

    comparison = compare(
        qrels=qrels,
        runs=[e.run for e in evaluations],
        metrics=METRICS,
        max_p=0.05,
        stat_test="student",
        make_comparable=True,
    )

    report = build_report(evaluations, questions, comparison, args.depth)
    print(report)

    save_outputs(args.output_dir, evaluations, report)


if __name__ == "__main__":
    main()
