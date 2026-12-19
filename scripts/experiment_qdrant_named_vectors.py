
import logging

from FlagEmbedding import BGEM3FlagModel
from qdrant_client import QdrantClient, models

from app.core.logging import setup_logging

setup_logging()

logger = logging.getLogger(__name__)

MODEL_NAME = "BAAI/bge-m3"


class QdrantClientWrapper:
    def __init__(self, url: str):
        self.client = QdrantClient(url=url)

    def create_collection(self, collection_name: str):
        if self.client.collection_exists(collection_name):
            logger.info("Collection already exists: %s", collection_name)
            return

        self.client.create_collection(
            collection_name=collection_name,
            vectors_config={
                "dense": models.VectorParams(
                    size=1024,
                    distance=models.Distance.COSINE,
                ),
                "colbert": models.VectorParams(
                    size=1024,
                    distance=models.Distance.COSINE,
                    multivector_config=models.MultiVectorConfig(
                        comparator=models.MultiVectorComparator.MAX_SIM
                    ),
                ),
            },
            sparse_vectors_config={
                "sparse": models.SparseVectorParams()
            },
        )

    def upsert(self, collection_name: str, points: list[models.PointStruct]):
        return self.client.upsert(
            collection_name=collection_name,
            points=points,
        )

    def retrieve(
        self,
        collection_name: str,
        ids: list[int | str],
        with_vectors: bool = True,
        with_payload: bool = True,
    ):
        return self.client.retrieve(
            collection_name=collection_name,
            ids=ids,
            with_vectors=with_vectors,
            with_payload=with_payload,
        )

    def query_points(
        self,
        collection_name: str,
        query: list[float] | models.SparseVector | models.FusionQuery,
        using: str | None = None,
        prefetch: list[models.Prefetch] | None = None,
        limit: int = 5,
        with_payload: bool = True,
    ):
        return self.client.query_points(
            collection_name=collection_name,
            query=query,
            using=using,
            prefetch=prefetch,
            limit=limit,
            with_payload=with_payload,
        )

def main() -> None:
    model = BGEM3FlagModel(
        MODEL_NAME,
        use_fp16=False,
    )

    chunks = [
        "Les dépenses informatiques de l'entreprise ont augmenté de 15 % en 2024."
    ]

    output = model.encode(
        chunks,
        batch_size=1,
        max_length=512,
        return_dense=True,
        return_sparse=True,
        return_colbert_vecs=True,
    )

    dense_vector = output["dense_vecs"][0]
    sparse_vector = output["lexical_weights"][0]
    colbert_vectors = output["colbert_vecs"][0]

    # Dense
    dense_vector = dense_vector.tolist()

    # Sparse
    sparse_indices = [
        int(token_id)
        for token_id in sparse_vector.keys()
    ]

    sparse_values = [
        float(weight)
        for weight in sparse_vector.values()
    ]

    # ColBERT
    colbert_vectors = colbert_vectors.tolist()

    qdrant_url = "http://localhost:6333"
    client_wrapper = QdrantClientWrapper(url=qdrant_url)
    client_wrapper.create_collection(collection_name="company_documents")

    point = models.PointStruct(
        id=1,
        vector={
            "dense": dense_vector,
            "sparse": models.SparseVector(
                indices=sparse_indices,
                values=sparse_values,
            ),
            "colbert": colbert_vectors,
        },
        payload={
            "text": chunks[0],
            "source": "rapport_2024.pdf",
            "page": 1,
            "year": 2024,
            "document_type": "financial",
        },
    )

    client_wrapper.upsert(
        collection_name="company_documents",
        points=[point],
    )

    logger.info("Point inserted successfully")

    query = "Quel est le montant de l'augmentation des dépenses informatiques en 2024 ?"

    query_output = model.encode(
        [query],
        return_dense=True,
        return_sparse=True,
        return_colbert_vecs=False,
    )

    # Dense representation
    dense_query = query_output["dense_vecs"][0].tolist()

    # Sparse representation
    sparse_query_dict = query_output["lexical_weights"][0]

    sparse_query = models.SparseVector(
        indices=[int(token_id) for token_id in sparse_query_dict.keys()],
        values=[float(weight) for weight in sparse_query_dict.values()],
    )

    results = client_wrapper.query_points(
        collection_name="company_documents",
        prefetch=[
            models.Prefetch(
                query=dense_query,
                using="dense",
                limit=20,
            ),
            models.Prefetch(
                query=sparse_query,
                using="sparse",
                limit=20,
            ),
        ],
        query=models.FusionQuery(
            fusion=models.Fusion.RRF,
        ),
        limit=5,
        with_payload=True,
    ).points

    for result in results:
        logger.info(
            "Hybrid Score: %.4f | Text: %s",
            result.score,
            result.payload["text"],
        )

    # retrieved_points = client_wrapper.retrieve(
    #     collection_name="company_documents",
    #     ids=[1],
    #     with_vectors=True,
    #     with_payload=True,
    # )

    # for point in retrieved_points:
    #     logger.info("Point ID: %s", point.id)
    #     logger.info("Payload: %s", point.payload)

    #     logger.info(
    #         "Vector names: %s",
    #         list(point.vector.keys()),
    #     )

    #     logger.info(
    #         "Dense shape: %s",
    #         len(point.vector["dense"]),
    #     )

    #     logger.info(
    #         "Sparse indices count: %s",
    #         len(point.vector["sparse"].indices),
    #     )

    #     logger.info(
    #         "ColBERT token count: %s",
    #         len(point.vector["colbert"]),
    #     )

    # logger.info("Dense dimension: %d", len(dense_vector))
    # logger.info("Sparse type: %s", type(sparse_vector))
    # logger.info("Sparse token count: %d", len(sparse_vector))
    # logger.info(
    #     "ColBERT shape: (%d, %d)",
    #     len(colbert_vectors),
    #     len(colbert_vectors[0]),
    # )

    # logger.info("Sparse sample: %s", list(sparse_vector.items())[:5])

if __name__ == "__main__":
    main()
