import logging

from app.embeddings.model import EmbeddingModel
from app.retrieval.dense import DenseRetriever
from app.vectorstore.client import create_qdrant_client
from app.vectorstore.collections import CollectionName
from app.vectorstore.repository import VectorRepository

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Exact file name stored in the "source" payload field (not a path).
# Set to None to search across all documents.
SOURCE_FILTER: str | None = "ml.pdf"


def main() -> None:

    # 1. Initialize embedding model
    embedding_model = EmbeddingModel(
        model_name="BAAI/bge-m3",
        use_fp16=False,
    )

    # 2. Initialize Qdrant
    client = create_qdrant_client()

    vector_repository = VectorRepository(
        client=client,
        collection_name=CollectionName.ML_ARTICLES.value,
    )

    # 3. Initialize retriever
    retriever = DenseRetriever(
        embedding_model=embedding_model,
        vector_repository=vector_repository,
    )

    # 4. Search
    queries = [
        "What is machine learning?",
        "How does deep learning work?",
        "What are neural networks?",
    ]

    for query in queries:

        logger.info("=" * 80)
        logger.info("Query: %s", query)

        results = retriever.search(
            query=query,
            limit=5,
            source=SOURCE_FILTER,
        )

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