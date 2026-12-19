
import logging

from qdrant_client import models

from app.embeddings.model import EmbeddingModel
from app.retrieval.exceptions import HybridRetrievalException
from app.retrieval.fusion import reciprocal_rank_fusion
from app.retrieval.schemas import RetrievedChunk
from app.vectorstore.repository import VectorRepository

logger = logging.getLogger(__name__)


class TripleHybridRetriever:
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
        prefetch_limit: int = 20,
        fusion_k: int = 60,
    ) -> list[RetrievedChunk]:

        if not query.strip():
            raise ValueError("Query cannot be empty.")

        if limit <= 0 or prefetch_limit <= 0 or fusion_k <= 0:
            raise ValueError("Limits and fusion_k must be positive.")

        try:
            # Generate all three representations in one model call.
            output = self.embedding_model.model.encode(
                [query],
                return_dense=True,
                return_sparse=True,
                return_colbert_vecs=True,
            )

            dense_vector = output["dense_vecs"][0].tolist()

            sparse_dict = output["lexical_weights"][0]
            sparse_vector = models.SparseVector(
                indices=[
                    int(token_id)
                    for token_id in sparse_dict.keys()
                ],
                values=[
                    float(weight)
                    for weight in sparse_dict.values()
                ],
            )

            colbert_vectors = output["colbert_vecs"][0].tolist()

            # Run the three retrieval methods.
            dense_points = self.vector_repository.search_dense(
                query_vector=dense_vector,
                limit=prefetch_limit,
            )

            sparse_points = self.vector_repository.search_sparse(
                query_vector=sparse_vector,
                limit=prefetch_limit,
            )

            colbert_points = self.vector_repository.search_colbert(
                query_vectors=colbert_vectors,
                limit=prefetch_limit,
            )

            def convert_points(points) -> list[RetrievedChunk]:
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

                return results

            dense_results = convert_points(dense_points)
            sparse_results = convert_points(sparse_points)
            colbert_results = convert_points(colbert_points)

            # Fuse the three ranked lists.
            fused_results = reciprocal_rank_fusion(
                rankings=[
                    dense_results,
                    sparse_results,
                    colbert_results,
                ],
                limit=limit,
                k=fusion_k,
            )

            logger.info(
                "Triple hybrid retrieval completed: "
                "dense=%d, sparse=%d, colbert=%d, fused=%d",
                len(dense_results),
                len(sparse_results),
                len(colbert_results),
                len(fused_results),
            )

            return fused_results

        except Exception as exc:
            logger.exception("Triple hybrid retrieval failed.")
            raise HybridRetrievalException(
                "Failed to perform triple hybrid retrieval."
            ) from exc
