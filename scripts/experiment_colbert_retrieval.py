import logging

from qdrant_client import QdrantClient

from app.embeddings.model import EmbeddingModel
from app.retrieval.colbert import ColBERTRetriever
from app.vectorstore.collections import CollectionName
from app.vectorstore.repository import VectorRepository

logger = logging.getLogger(__name__)


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )

    embedding_model = EmbeddingModel(
        model_name="BAAI/bge-m3",
        use_fp16=False,
    )

    client = QdrantClient(url="http://localhost:6333")

    repository = VectorRepository(
        client=client,
        collection_name=CollectionName.ML_ARTICLES.value,
    )

    retriever = ColBERTRetriever(
        embedding_model=embedding_model,
        vector_repository=repository,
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
                "Rank: %d | Score: %.4f | Page: %s | Source: %s",
                rank,
                result.score,
                result.page,
                result.source,
            )
            logger.info("Text: %s", result.text[:300])


if __name__ == "__main__":
    main()
