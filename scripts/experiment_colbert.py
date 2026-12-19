
import logging

from FlagEmbedding import BGEM3FlagModel

import numpy as np

from app.core.logging import setup_logging

setup_logging()
logger = logging.getLogger(__name__)

def maxsim_score(
    query_vectors: np.ndarray,
    document_vectors: np.ndarray,
) -> float:
    similarity_matrix = query_vectors @ document_vectors.T

    max_similarities = similarity_matrix.max(axis=1)

    return float(max_similarities.sum())


def analyze_token_matching(
    query_vectors: np.ndarray,
    document_vectors: np.ndarray,
    query_tokens: list[str],
    document_tokens: list[str],
) -> None:
    similarity_matrix = query_vectors @ document_vectors.T

    best_indices = similarity_matrix.argmax(axis=1)
    best_scores = similarity_matrix.max(axis=1)

    for i, (token, best_index, score) in enumerate(
        zip(query_tokens, best_indices, best_scores)
    ):
        logger.info(
            "Query token: %-12s | Best document token: %-12s | Score: %.4f",
            token,
            document_tokens[best_index],
            score,
        )


def main() -> None:
    texts = [
        "Le chat poursuit le chien.",
        "Le chien poursuit le chat.",
        "Le chat est poursuivi par le chien.",
    ]

    model = BGEM3FlagModel(
        "BAAI/bge-m3",
        use_fp16=False,
    )

    output = model.encode(
        texts,
        batch_size=4,
        max_length=512,
        return_dense=False,
        return_sparse=False,
        return_colbert_vecs=True,
    )

    logger.info("Output keys: %s", output.keys())

    colbert_embeddings = output["colbert_vecs"]


    tokenizer = model.tokenizer

    token_sequences = []

    for text in texts:
        encoded = tokenizer(
            text,
            add_special_tokens=True,
            truncation=True,
            max_length=512,
        )

        tokens = tokenizer.convert_ids_to_tokens(
            encoded["input_ids"]
        )

        # BGE-M3 ColBERT exclut le premier token spécial.
        token_sequences.append(tokens[1:])

    # Comparaison de la phrase 1 avec les documents 1 et 2.
    query_vectors = colbert_embeddings[0]
    query_tokens = token_sequences[0]

    for document_index in [0, 1, 2]:
        logger.info(
            "Matching Query 1 vs Document %d",
            document_index + 1,
        )

        analyze_token_matching(
            query_vectors,
            colbert_embeddings[document_index],
            query_tokens,
            token_sequences[document_index],
        )


    # tokenizer = model.tokenizer
    # for i, vectors in enumerate(colbert_embeddings):
    #     logger.info("Text %d: %s", i + 1, texts[i])
    #     logger.info("Representation shape: %s", vectors.shape)
    
    #     encoded = tokenizer(
    #         texts[i],
    #         add_special_tokens=True,
    #         truncation=True,
    #         max_length=512,
    #     )

    #     tokens = tokenizer.convert_ids_to_tokens(
    #         encoded["input_ids"]
    #     )

    #     logger.info("Text %d: %s", i + 1, texts[i])
    #     logger.info("Tokens: %s", tokens)
    #     logger.info("Number of tokens: %d", len(tokens))
    #     logger.info("Number of ColBERT vectors: %d", len(vectors))
    #     logger.info("Representation shape: %s", vectors.shape)



    # logger.info("Starting MaxSim experiments")

    # for i, query_vectors in enumerate(colbert_embeddings):
    #     for j, document_vectors in enumerate(colbert_embeddings):
    #         score = maxsim_score(
    #             query_vectors,
    #             document_vectors,
    #         )

    #         logger.info(
    #             "Query %d vs Document %d | MaxSim: %.4f",
    #             i + 1,
    #             j + 1,
    #             score,
    #         )


if __name__ == "__main__":
    main()
