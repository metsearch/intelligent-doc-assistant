import logging

from FlagEmbedding import FlagReranker

logger = logging.getLogger(__name__)


class RerankerModel:
    def __init__(
        self,
        model_name: str = "BAAI/bge-reranker-v2-m3",
        use_fp16: bool = False,
    ) -> None:
        self.model_name = model_name

        logger.info("Loading reranker model: %s", model_name)

        self.model = FlagReranker(
            model_name,
            use_fp16=use_fp16,
        )

        logger.info("Reranker model loaded successfully.")

    def predict(
        self,
        query: str,
        documents: list[str],
        batch_size: int = 16,
        max_length: int = 512,
    ) -> list[float]:

        if not query.strip():
            raise ValueError("Query cannot be empty.")

        if not documents:
            return []

        sentence_pairs = [
            [query, document]
            for document in documents
        ]

        scores = self.model.compute_score(
            sentence_pairs,
            batch_size=batch_size,
            max_length=max_length,
            normalize=False,
        )

        if isinstance(scores, (int, float)):
            return [float(scores)]

        return [float(score) for score in scores]