
import logging
from typing import Protocol

from app.retrieval.schemas import RetrievedChunk

logger = logging.getLogger(__name__)


class RerankerModel(Protocol):
    """Anything that scores documents against a query, in input order.

    Implemented by app.reranking.model.RerankerModel (local BGE) and
    app.reranking.cohere.CohereRerankerModel (Cohere API).
    """

    def predict(
        self,
        query: str,
        documents: list[str],
        batch_size: int = ...,
        max_length: int = ...,
    ) -> list[float]: ...


class RerankingService:
    def __init__(
        self,
        reranker_model: RerankerModel,
        batch_size: int = 16,
        max_length: int = 512,
    ) -> None:
        self.reranker_model = reranker_model
        self.batch_size = batch_size
        self.max_length = max_length

    def rerank(
        self,
        query: str,
        chunks: list[RetrievedChunk],
        top_k: int | None = None,
    ) -> list[RetrievedChunk]:
        if not query.strip():
            raise ValueError("Query cannot be empty.")

        if not chunks:
            return []

        if top_k is not None and top_k <= 0:
            raise ValueError("top_k must be greater than zero.")

        documents = [chunk.text for chunk in chunks]

        scores = self.reranker_model.predict(
            query=query,
            documents=documents,
            batch_size=self.batch_size,
            max_length=self.max_length,
        )

        if len(scores) != len(chunks):
            raise RuntimeError(
                "The reranker returned a different number of scores "
                "than the number of input chunks."
            )

        ranked_chunks = [
            chunk.model_copy(update={"score": score})
            for chunk, score in zip(chunks, scores)
        ]

        ranked_chunks.sort(
            key=lambda chunk: chunk.score,
            reverse=True,
        )

        if top_k is not None:
            ranked_chunks = ranked_chunks[:top_k]

        logger.info(
            "Reranking completed: %d chunks processed, %d returned.",
            len(chunks),
            len(ranked_chunks),
        )

        return ranked_chunks
