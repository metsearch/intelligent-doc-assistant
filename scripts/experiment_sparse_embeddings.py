
import logging

from FlagEmbedding import BGEM3FlagModel

from app.core.logging import setup_logging

setup_logging()
logger = logging.getLogger(__name__)

def sparse_similarity(vector_a: dict, vector_b: dict) -> float:
    common_tokens = vector_a.keys() & vector_b.keys()

    return sum(
        vector_a[token] * vector_b[token]
        for token in common_tokens
    )

def main() -> None:
    model = BGEM3FlagModel(
        "BAAI/bge-m3",
        use_fp16=False,
    )

    texts = [
        "Le chat poursuit le chien.",
        "Le chien poursuit le chat.",
        "Le chat est poursuivi par le chien.",
        "Le machine learning permet de créer des modèles prédictifs.",
    ]

    output = model.encode(
        texts,
        batch_size=4,
        max_length=512,
        return_dense=True,
        return_sparse=True,
        return_colbert_vecs=False,
    )

    sparse_embeddings = output["lexical_weights"]

    tokenizer = model.tokenizer

    for index, (text, weights) in enumerate(
        zip(texts, sparse_embeddings, strict=True)
    ):
        logger.info("Text %d: %s", index + 1, text)
        logger.info("Number of weighted tokens: %d", len(weights))

        for token_id, weight in weights.items():
            token = tokenizer.convert_ids_to_tokens(int(token_id))

            logger.info(
                "Token: %-20s | ID: %-8s | Weight: %.4f",
                token,
                token_id,
                weight,
            )

    similarity_1_2 = sparse_similarity(
        sparse_embeddings[0],
        sparse_embeddings[1],
    )

    similarity_1_3 = sparse_similarity(
        sparse_embeddings[0],
        sparse_embeddings[2],
    )

    logger.info("Sparse similarity 1-2: %.4f", similarity_1_2)
    logger.info("Sparse similarity 1-3: %.4f", similarity_1_3)


if __name__ == "__main__":
    main()
