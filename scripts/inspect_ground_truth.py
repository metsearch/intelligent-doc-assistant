
import argparse
import json
import logging
from pathlib import Path
from typing import Any

from qdrant_client import QdrantClient

from app.evaluation.dataset import DATASET_DIR

logger = logging.getLogger(__name__)


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def normalize_questions(data: Any) -> dict[str, str]:
    """Support dictionary and list-based question datasets."""
    questions = {}

    if isinstance(data, dict):
        for question_id, value in data.items():
            if isinstance(value, str):
                questions[question_id] = value
            elif isinstance(value, dict):
                questions[question_id] = (
                    value.get("question")
                    or value.get("query")
                    or value.get("text")
                    or ""
                )

    elif isinstance(data, list):
        for item in data:
            question_id = item.get("id") or item.get("query_id")
            question = item.get("question") or item.get("query")

            if question_id and question:
                questions[question_id] = question

    return questions


def inspect_ground_truth(
    client: QdrantClient,
    collection_name: str,
    questions: dict[str, str],
    qrels: dict[str, dict[str, int]],
    expected_source: str | None = None,
) -> None:
    # Collect all unique chunk IDs.
    chunk_ids = list({
        chunk_id
        for relevant_chunks in qrels.values()
        for chunk_id in relevant_chunks
    })

    logger.info("Questions: %d", len(questions))
    logger.info("Queries with judgments: %d", len(qrels))
    logger.info("Unique chunk IDs to retrieve: %d", len(chunk_ids))

    # Retrieve all annotated chunks from Qdrant.
    points = client.retrieve(
        collection_name=collection_name,
        ids=chunk_ids,
        with_payload=True,
    )

    points_by_id = {str(point.id): point for point in points}

    logger.info("Retrieved %d/%d chunks.", len(points), len(chunk_ids))

    missing_ids = set(chunk_ids) - set(points_by_id)

    if missing_ids:
        logger.error("Missing chunk IDs: %s", sorted(missing_ids))

    source_mismatches = []

    for query_id, relevant_chunks in qrels.items():
        question = questions.get(query_id, "[QUESTION NOT FOUND]")

        logger.info("\n%s", "=" * 100)
        logger.info("QUERY ID: %s", query_id)
        logger.info("QUESTION: %s", question)
        logger.info("-" * 100)

        for chunk_id, relevance in relevant_chunks.items():
            point = points_by_id.get(chunk_id)

            if point is None:
                logger.error("Chunk not found: %s", chunk_id)
                continue

            payload = point.payload or {}

            source = payload.get("source", "UNKNOWN")
            page = payload.get("page", "UNKNOWN")
            text = payload.get("text", "[TEXT NOT FOUND]")

            logger.info("CHUNK ID: %s", chunk_id)
            logger.info("RELEVANCE: %s", relevance)
            logger.info("SOURCE: %s", source)
            logger.info("PAGE: %s", page)
            logger.info("TEXT:\n%s", text)
            logger.info("-" * 100)

            if expected_source and source != expected_source:
                source_mismatches.append(
                    (query_id, chunk_id, source)
                )

    logger.info("\n%s", "=" * 100)
    logger.info("INSPECTION SUMMARY")
    logger.info("Total annotated chunks: %d", len(chunk_ids))
    logger.info("Successfully retrieved: %d", len(points))
    logger.info("Missing chunks: %d", len(missing_ids))
    logger.info("Source mismatches: %d", len(source_mismatches))

    if source_mismatches:
        for query_id, chunk_id, source in source_mismatches:
            logger.warning(
                "Query %s | Chunk %s | Unexpected source: %s",
                query_id,
                chunk_id,
                source,
            )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Inspect retrieval evaluation ground truth."
    )

    parser.add_argument(
        "--questions",
        type=Path,
        default=DATASET_DIR / "questions.json",
    )
    parser.add_argument(
        "--qrels",
        type=Path,
        default=DATASET_DIR / "qrels.json",
    )
    parser.add_argument(
        "--collection",
        type=str,
        default="ml_articles",
    )
    parser.add_argument(
        "--url",
        type=str,
        default="http://localhost:6333",
    )
    parser.add_argument(
        "--expected-source",
        type=str,
        default=None,
        help="Optional exact source value to validate.",
    )

    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )

    questions_data = load_json(args.questions)
    qrels = load_json(args.qrels)
    questions = normalize_questions(questions_data)

    client = QdrantClient(url=args.url)

    try:
        inspect_ground_truth(
            client=client,
            collection_name=args.collection,
            questions=questions,
            qrels=qrels,
            expected_source=args.expected_source,
        )
    finally:
        client.close()


if __name__ == "__main__":
    main()
