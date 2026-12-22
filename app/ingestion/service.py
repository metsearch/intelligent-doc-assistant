
import logging
from pathlib import Path
from typing import Any
from uuid import NAMESPACE_URL, uuid5

from app.embeddings.model import EmbeddingModel
from app.ingestion.chunker import TokenAwareChunker
from app.ingestion.loader import PDFLoader
from app.ingestion.models import Document
from app.vectorstore.repository import VectorRepository
from app.vectorstore.schemas import VectorPayload, VectorPoint

logger = logging.getLogger(__name__)


class IngestionService:
    """Load -> chunk -> embed -> store a document in Qdrant."""

    def __init__(
        self,
        loader: PDFLoader,
        chunker: TokenAwareChunker,
        embedding_model: EmbeddingModel,
        vector_repository: VectorRepository,
        embedding_batch_size: int = 16,
        upload_batch_size: int = 1,
    ) -> None:
        self.loader = loader
        self.chunker = chunker
        self.embedding_model = embedding_model
        self.vector_repository = vector_repository
        self.embedding_batch_size = embedding_batch_size
        self.upload_batch_size = upload_batch_size

    
    def ingest(self, file_path: str | Path) -> int:
        """Ingest a PDF document into Qdrant."""

        logger.info("Starting ingestion: %s", file_path)

        # 1. Load PDF
        documents = self.loader.load(file_path)
        logger.info("Loaded %d pages.", len(documents))

        # 2. Generate chunks
        chunks = self.chunker.split_documents(documents)
        logger.info("Generated %d chunks.", len(chunks))

        if not chunks:
            logger.warning("No chunks generated from %s", file_path)
            return 0

        # 3-5. Embed and upload chunks incrementally
        inserted_count = 0

        for batch_start in range(0, len(chunks), self.embedding_batch_size):
            batch_chunks = chunks[batch_start:batch_start + self.embedding_batch_size]
            texts = [chunk.page_content for chunk in batch_chunks]

            embeddings = self.embedding_model.encode(
                texts,
                batch_size=self.embedding_batch_size,
            )

            points = [
                self._build_point(
                    chunk=chunk,
                    embeddings=embeddings,
                    index_in_batch=i,
                    chunk_index=batch_start + i,
                    file_path=file_path,
                )
                for i, chunk in enumerate(batch_chunks)
            ]

            self.vector_repository.upload_points(
                points,
                batch_size=self.upload_batch_size,
            )

            inserted_count += len(points)

        logger.info(
            "Ingestion completed: %d chunks inserted from %s.",
            inserted_count,
            file_path,
        )

        return inserted_count

    @staticmethod
    def _build_point(
        chunk: Document,
        embeddings: dict[str, Any],
        index_in_batch: int,
        chunk_index: int,
        file_path: str | Path,
    ) -> VectorPoint:
        """Turn one chunk and its BGE-M3 outputs into a Qdrant point."""
        source = str(chunk.metadata.get("source", file_path))
        page = chunk.metadata.get("page")

        # Deterministic id: re-ingesting the same document overwrites its points.
        point_id = uuid5(NAMESPACE_URL, f"{source}:{page}:{chunk_index}")

        sparse = embeddings["lexical_weights"][index_in_batch]

        return VectorPoint(
            id=point_id,
            dense=embeddings["dense_vecs"][index_in_batch].tolist(),
            sparse={
                int(token_id): float(weight)
                for token_id, weight in sparse.items()
            },
            colbert=embeddings["colbert_vecs"][index_in_batch].tolist(),
            payload=VectorPayload(
                text=chunk.page_content,
                source=source,
                page=page,
                document_type=chunk.metadata.get("document_type"),
            ),
        )