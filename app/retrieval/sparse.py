
import logging

from qdrant_client import models

from app.embeddings.model import EmbeddingModel
from app.retrieval.exceptions import SparseRetrievalException
from app.retrieval.schemas import RetrievedChunk
from app.vectorstore.repository import VectorRepository

logger = logging.getLogger(__name__)


class SparseRetriever:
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
            raise ValueError("Query cannot be empty")

        if limit <= 0:
            raise ValueError("Limit must be greater than zero")

        try:
            output = self.embedding_model.model.encode(
                [query],
                return_dense=False,
                return_sparse=True,
                return_colbert_vecs=False,
            )

            sparse_dict = output["lexical_weights"][0]

            query_vector = models.SparseVector(
                indices=[
                    int(token_id)
                    for token_id in sparse_dict.keys()
                ],
                values=[
                    float(weight)
                    for weight in sparse_dict.values()
                ],
            )

            points = self.vector_repository.search_sparse(
                query_vector=query_vector,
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
                "Sparse retrieval completed: %d results",
                len(results),
            )

            return results

        except Exception as exc:
            logger.exception("Sparse retrieval failed")
            raise SparseRetrievalException(
                "Failed to perform sparse retrieval"
            ) from exc
