
import logging

from app.embeddings.model import EmbeddingModel
from app.retrieval.exceptions import ColBERTSearchException
from app.retrieval.schemas import RetrievedChunk
from app.vectorstore.repository import VectorRepository

logger = logging.getLogger(__name__)


class ColBERTRetriever:
    def __init__(
        self,
        embedding_model: EmbeddingModel,
        vector_repository: VectorRepository,
    ) -> None:
        self.embedding_model = embedding_model
        self.vector_repository = vector_repository

    def search(
        self,
        query: str,
        limit: int = 5,
    ) -> list[RetrievedChunk]:

        if not query.strip():
            raise ValueError("Query cannot be empty.")

        if limit <= 0:
            raise ValueError("Limit must be greater than zero.")

        try:
            # Generate ColBERT token-level vectors
            output = self.embedding_model.model.encode(
                [query],
                return_dense=False,
                return_sparse=False,
                return_colbert_vecs=True,
            )

            query_vectors = output["colbert_vecs"][0].tolist()

            # Search in Qdrant
            points = self.vector_repository.search_colbert(
                query_vectors=query_vectors,
                limit=limit,
            )

            results = []

            for point in points:
                payload = point.payload or {}

                results.append(
                    RetrievedChunk(
                        id=str(point.id),
                        text=payload["text"],
                        source=payload["source"],
                        page=payload.get("page"),
                        document_type=payload.get("document_type"),
                        score=point.score,
                        metadata=payload.get("metadata", {}),
                    )
                )

            logger.info(
                "ColBERT retrieval completed: %d results for query.",
                len(results),
            )

            return results

        except Exception as exc:
            logger.exception("ColBERT retrieval failed.")
            raise ColBERTSearchException(
                "Failed to perform ColBERT retrieval."
            ) from exc