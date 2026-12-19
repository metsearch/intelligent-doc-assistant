
import logging

from app.retrieval.schemas import RetrievedChunk

logger = logging.getLogger(__name__)


def reciprocal_rank_fusion(
    rankings: list[list[RetrievedChunk]],
    limit: int = 5,
    k: int = 60,
) -> list[RetrievedChunk]:
    """
    Merge multiple ranked lists using Reciprocal Rank Fusion.
    """
    if limit <= 0:
        raise ValueError("Limit must be greater than zero.")

    if k <= 0:
        raise ValueError("k must be greater than zero.")

    scores: dict[str, float] = {}
    chunks: dict[str, RetrievedChunk] = {}

    for ranking in rankings:
        for rank, chunk in enumerate(ranking, start=1):
            chunk_id = chunk.id

            scores[chunk_id] = scores.get(chunk_id, 0.0) + (
                1.0 / (k + rank)
            )

            # Keep one representative of each chunk.
            chunks.setdefault(chunk_id, chunk)

    sorted_ids = sorted(
        scores,
        key=lambda chunk_id: scores[chunk_id],
        reverse=True,
    )

    results = [
        chunks[chunk_id].model_copy(
            update={"score": scores[chunk_id]}
        )
        for chunk_id in sorted_ids[:limit]
    ]

    logger.info(
        "RRF fusion completed: %d unique chunks from %d rankings.",
        len(scores),
        len(rankings),
    )

    return results
