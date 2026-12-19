import logging

import cohere

from app.core.config import settings

logger = logging.getLogger(__name__)


class CohereRerankerModel:
    """Drop-in replacement for RerankerModel backed by the Cohere Rerank API.

    predict() returns one score per input document, in input order, exactly
    like the local BGE reranker, so RerankingService works unchanged.
    """

    def __init__(
        self,
        model_name: str = settings.RERANK_MODEL_NAME,
        api_key: str | None = settings.COHERE_API_KEY,
        timeout: float = 30.0,
    ) -> None:
        if not api_key:
            raise ValueError("COHERE_API_KEY is not set (add it to .env).")

        self.model_name = model_name
        self.client = cohere.ClientV2(api_key=api_key, timeout=timeout)

        logger.info("Cohere reranker initialized: model=%s", model_name)

    def predict(
        self,
        query: str,
        documents: list[str],
        batch_size: int = 16,  # unused: kept for interface compatibility
        max_length: int = 512,
    ) -> list[float]:
        if not query.strip():
            raise ValueError("Query cannot be empty.")

        if not documents:
            return []

        response = self.client.rerank(
            model=self.model_name,
            query=query,
            documents=documents,
            top_n=len(documents),
            max_tokens_per_doc=max_length,
        )

        # Cohere returns results sorted by relevance; map back to input order.
        scores = [0.0] * len(documents)
        for result in response.results:
            scores[result.index] = float(result.relevance_score)

        return scores
