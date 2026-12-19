import logging

from app.embeddings.model import EmbeddingModel
from app.retrieval.exceptions import DenseRetrievalException
from app.retrieval.schemas import RetrievedChunk
from app.vectorstore.repository import VectorRepository

logger = logging.getLogger(__name__)


class DenseRetriever:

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
        source: str | None = None,
    ) -> list[RetrievedChunk]:
        """Search by dense similarity.

        source: optional exact file name stored in the payload (e.g. "ml.pdf")
        to restrict the search to a single document.
        """

        if not query.strip():
            raise ValueError("Query cannot be empty")

        if limit <= 0:
            raise ValueError("Limit must be greater than zero")

        try:
            # 1. Generate query embedding
            embedding_output = self.embedding_model.encode([query])
            query_vector = embedding_output["dense_vecs"][0].tolist()

            # 2. Search in Qdrant
            points = self.vector_repository.search_dense(
                query_vector=query_vector,
                limit=limit,
                source=source,
            )

            # 3. Convert Qdrant results into application schemas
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
                "Dense retrieval completed: %d results",
                len(results),
            )

            return results

        except Exception as exc:
            logger.exception("Dense retrieval failed")

            raise DenseRetrievalException(
                "Failed to perform dense retrieval"
            ) from exc