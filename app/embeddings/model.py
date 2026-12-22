
import logging

from FlagEmbedding import BGEM3FlagModel

from app.embeddings.exceptions import EmbeddingException

logger = logging.getLogger(__name__)


class EmbeddingModel:
    def __init__(
        self,
        model_name: str = "BAAI/bge-m3",
        use_fp16: bool = False,
    ) -> None:
        self.model_name = model_name

        logger.info("Loading embedding model: %s", model_name)

        try:
            self.model = BGEM3FlagModel(
                model_name,
                use_fp16=use_fp16,
            )
        except Exception as exc:
            logger.exception("Failed to load embedding model: %s", model_name)
            raise EmbeddingException(
                f"Failed to load embedding model: {model_name}"
            ) from exc

        logger.info("Embedding model loaded successfully")

    def encode(
        self,
        texts: list[str],
        batch_size: int = 16,
        max_length: int = 512,
        return_dense: bool = True,
        return_sparse: bool = True,
        return_colbert: bool = True,
    ) -> dict[str, object]:
        """Encode texts with BGE-M3.

        Turn off the representations you don't need to save compute
        (e.g. a sparse-only retriever passes return_dense=False,
        return_colbert=False). Disabled keys are absent from the result.
        """
        if not texts:
            return {
                "dense_vecs": [],
                "lexical_weights": [],
                "colbert_vecs": [],
            }

        try:
            return self.model.encode(
                texts,
                batch_size=batch_size,
                max_length=max_length,
                return_dense=return_dense,
                return_sparse=return_sparse,
                return_colbert_vecs=return_colbert,
            )
        except Exception as exc:
            logger.exception("Failed to generate embeddings")
            raise EmbeddingException("Failed to generate embeddings") from exc
