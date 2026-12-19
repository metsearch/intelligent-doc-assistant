
import logging
from pathlib import Path

from app.core.logging import setup_logging
from app.embeddings.model import EmbeddingModel
from app.ingestion.chunker import TokenAwareChunker
from app.ingestion.loader import PDFLoader
from app.ingestion.tokenizer import DocumentTokenizer
from app.pipeline.ingestion_pipeline import IngestionPipeline
from app.vectorstore.client import create_qdrant_client
from app.vectorstore.collections import CollectionName
from app.vectorstore.repository import VectorRepository


def main() -> None:
    setup_logging()
    logger = logging.getLogger(__name__)

    file_path = Path("data/articles/ml.pdf")

    if not file_path.exists():
        logger.error("PDF file not found: %s", file_path)
        return

    # Initialize components
    loader = PDFLoader()
    tokenizer = DocumentTokenizer()
    chunker = TokenAwareChunker(tokenizer=tokenizer)
    embedding_model = EmbeddingModel()

    client = create_qdrant_client()

    try:
        repository = VectorRepository(
            client=client,
            collection_name=CollectionName.ML_ARTICLES.value,
        )

        # Initialize collection
        repository.create_collection()
        repository.create_payload_indexes()

        # Build pipeline
        pipeline = IngestionPipeline(
            loader=loader,
            chunker=chunker,
            embedding_model=embedding_model,
            vector_repository=repository,
            embedding_batch_size=16,
            upload_batch_size=1,
        )

        # Execute ingestion
        inserted_count = pipeline.ingest(file_path)

        logger.info(
            "Successfully ingested %d chunks.",
            inserted_count,
        )

        # Verify Qdrant
        total_points = repository.count()
        logger.info("Total points in collection: %d", total_points)

    finally:
        client.close()


if __name__ == "__main__":
    main()
