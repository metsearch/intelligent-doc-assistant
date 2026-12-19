
import logging

from app.embeddings.model import EmbeddingModel
from app.retrieval.sparse import SparseRetriever
from app.retrieval.hybrid import HybridRetriever
from app.vectorstore.collections import CollectionName
from app.vectorstore.client import create_qdrant_client
from app.vectorstore.repository import VectorRepository

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def main() -> None:
    embedding_model = EmbeddingModel(
        model_name="BAAI/bge-m3",
        use_fp16=False,
    )

    client = create_qdrant_client()

    vector_repository = VectorRepository(
        client=client,
        collection_name=CollectionName.ML_ARTICLES.value,
    )

    retriever = HybridRetriever(
        embedding_model=embedding_model,
        vector_repository=vector_repository,
    )

    queries = [
        "What is machine learning?",
        "How does deep learning work?",
        "What are neural networks?",
    ]

    for query in queries:
        logger.info("=" * 80)
        logger.info("Query: %s", query)

        results = retriever.search(query=query, limit=5)

        for rank, result in enumerate(results, start=1):
            logger.info(
                "Rank: %d | ID: %s | Score: %.4f | Source: %s | Page: %s",
                rank,
                result.id,
                result.score,
                result.source,
                result.page,
            )
            logger.info("Text: %s", result.text[:300])


if __name__ == "__main__":
    main()
