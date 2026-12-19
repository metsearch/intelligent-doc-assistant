import logging

from app.retrieval.dense import DenseRetriever
from app.retrieval.sparse import SparseRetriever
from app.retrieval.hybrid import HybridRetriever
from app.retrieval.colbert import ColBERTRetriever
from app.retrieval.triple_hybrid import TripleHybridRetriever
from app.retrieval.schemas import RetrievedChunk

logger = logging.getLogger(__name__)


class RetrievalService:

    def __init__(
        self,
        dense: DenseRetriever,
        sparse: SparseRetriever,
        colbert: ColBERTRetriever,
        hybrid: HybridRetriever,
        triple_hybrid: TripleHybridRetriever,
    ) -> None:
        self.retrievers = {
            "dense": dense,
            "sparse": sparse,
            "colbert": colbert,
            "hybrid": hybrid,
            "triple_hybrid": triple_hybrid,
        }

    def search(
        self,
        query: str,
        strategy: str = "dense",
        limit: int = 20,
    ) -> list[RetrievedChunk]:

        retriever = self.retrievers.get(strategy)

        if retriever is None:
            raise ValueError(
                f"Unknown retrieval strategy: {strategy}"
            )

        logger.info(
            "Retrieval started: strategy=%s, limit=%d",
            strategy,
            limit,
        )

        return retriever.search(query, limit=limit)