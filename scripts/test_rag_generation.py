
import logging
import time

from qdrant_client import QdrantClient

from app.core.logging import setup_logging
from app.embeddings.model import EmbeddingModel
from app.generation.context_builder import ContextBuilder
from app.generation.llm import LLMService
from app.generation.service import RAGGenerationService
from app.ingestion.tokenizer import DocumentTokenizer
from app.reranking.cohere import CohereRerankerModel
from app.reranking.service import RerankingService
from app.retrieval.dense import DenseRetriever
from app.vectorstore.collections import CollectionName
from app.vectorstore.repository import VectorRepository

setup_logging()
logger = logging.getLogger(__name__)


def main() -> None:
    qdrant_client = QdrantClient(
        url="http://localhost:6333"
    )

    vector_repository = VectorRepository(
        client=qdrant_client,
        collection_name=CollectionName.ML_ARTICLES.value,
    )

    embedding_model = EmbeddingModel(
        use_fp16=False
    )

    retriever = DenseRetriever(
        embedding_model=embedding_model,
        vector_repository=vector_repository,
    )

    reranker_model = CohereRerankerModel()

    reranking_service = RerankingService(
        reranker_model=reranker_model,
    )

    tokenizer = DocumentTokenizer()

    context_builder = ContextBuilder(
        tokenizer=tokenizer,
        max_tokens=3000,
        max_chunks=8,
    )

    llm_service = LLMService(
        temperature=0.0,
        max_tokens=1024,
    )

    rag = RAGGenerationService(
        retriever=retriever,
        reranking_service=reranking_service,
        context_builder=context_builder,
        llm_service=llm_service,
        retrieval_k=20,
    )

    question = "What is the difference between supervised and unsupervised learning?"

    start = time.perf_counter()
    assembled_context, answer_stream = rag.stream(question)
    logger.info("QUESTION: %s", question)

    first_token_at = None
    print("\nANSWER:\n", end="", flush=True)
    for piece in answer_stream:
        if first_token_at is None:
            first_token_at = time.perf_counter() - start
        print(piece, end="", flush=True)
    print("\n")

    total = time.perf_counter() - start
    logger.info(
        "FIRST TOKEN: %.2fs | TOTAL: %.2fs",
        first_token_at or total,
        total,
    )
    logger.info("CONTEXT TOKENS: %d", assembled_context.token_count)

    for chunk in assembled_context.chunks:
        logger.info(
            "SOURCE: %s | PAGE: %s | SCORE: %.4f",
            chunk.source,
            chunk.page,
            chunk.score,
        )


if __name__ == "__main__":
    main()
