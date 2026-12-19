
import logging

import numpy as np

from app.core.logging import setup_logging
from app.embeddings.model import EmbeddingModel

logger = logging.getLogger(__name__)
setup_logging()

def cosine_similarity(
    vector_a: list[float],
    vector_b: list[float],
) -> float:
    a = np.asarray(vector_a)
    b = np.asarray(vector_b)

    return float(
        np.dot(a, b)
        / (np.linalg.norm(a) * np.linalg.norm(b))
    )

def main(texts: list[str]) -> None:

    model = EmbeddingModel(use_fp16=False)

    embeddings = model.encode(texts)

    logger.info("Number of embeddings: %d", len(embeddings))
    logger.info("Embedding dimension: %d", len(embeddings[0]))

    similarity = cosine_similarity(
        embeddings[0],
        embeddings[1],
    )

    logger.info(
        "Similarity between text 1 and text 2: %.4f",
        similarity,
    )

    return embeddings 


def cosine_similarity_matrix(
    embeddings: list[list[float]],
) -> np.ndarray:
    vectors = np.asarray(embeddings)

    norms = np.linalg.norm(vectors, axis=1, keepdims=True)

    normalized_vectors = vectors / np.maximum(norms, 1e-12)

    return normalized_vectors @ normalized_vectors.T


if __name__ == "__main__":
    texts = [
        # 1. Machine Learning
        "Le machine learning permet de créer des modèles prédictifs.",

        # 2. Reformulation en français
        "L'apprentissage automatique est utilisé pour faire des prédictions.",

        # 3. Sujet sans rapport
        "La recette traditionnelle du poulet yassa.",

        # 4. Concept proche
        "Le deep learning est une branche du machine learning.",

        # 5. Même mots, ordre inversé
        "Le chat poursuit le chien.",

        # 6. Phrase originale
        "Le chien poursuit le chat.",

        # 7. Traduction anglaise du texte 1
        "Machine learning makes it possible to build predictive models.",
    ]

    texts_2 = [
        "Le chat poursuit le chien.",
        "Le chien poursuit le chat.",
        "Le chat est poursuivi par le chien.",
    ]
    embeddings = main(texts_2)
    similarity_matrix = cosine_similarity_matrix(embeddings)
    
    for i in range(len(texts_2)):
        for j in range(len(texts_2)):
            logger.info(
                "Similarity text %d vs text %d: %.4f",
                i + 1,
                j + 1,
                similarity_matrix[i, j],
            )