import logging

from qdrant_client import QdrantClient, models
from qdrant_client.http.exceptions import UnexpectedResponse

from app.vectorstore.exceptions import (
    InvalidVectorPointException,
    VectorStoreOperationException,
)
from app.vectorstore.schemas import VectorPoint

logger = logging.getLogger(__name__)


class VectorRepository:

    def __init__(
        self,
        client: QdrantClient,
        collection_name: str,
    ) -> None:
        self.client = client
        self.collection_name = collection_name

    def _to_qdrant_point(self, point: VectorPoint) -> models.PointStruct:
        """Convert a VectorPoint to a Qdrant PointStruct."""

        if point.sparse is None:
            raise InvalidVectorPointException(
                "Sparse representation is missing."
            )

        if not point.sparse:
            raise InvalidVectorPointException(
                "Sparse representation is empty."
            )

        if point.colbert is None:
            raise InvalidVectorPointException(
                "ColBERT representation is missing."
            )

        if not point.colbert:
            raise InvalidVectorPointException(
                "ColBERT representation is empty."
            )

        vectors = {
            "dense": point.dense,
            "sparse": models.SparseVector(
                indices=list(point.sparse.keys()),
                values=list(point.sparse.values()),
            ),
            "colbert": point.colbert,
        }

        return models.PointStruct(
            id=point.id,
            vector=vectors,
            payload=point.payload.model_dump(exclude_none=True),
        )

    def upsert(self, points: list[VectorPoint]) -> None:
        """Upsert a list of VectorPoints into the Qdrant collection."""

        if not points:
            return

        qdrant_points = [
            self._to_qdrant_point(point)
            for point in points
        ]

        try:
            self.client.upsert(
                collection_name=self.collection_name,
                points=qdrant_points,
            )
        except UnexpectedResponse as exc:
            logger.exception("Failed to upsert points into Qdrant.")
            raise VectorStoreOperationException(
                "Failed to upsert points into Qdrant."
            ) from exc

    def get_by_ids(self, ids: list[str]) -> list[models.Record]:
        """Retrieve points from Qdrant by their IDs."""

        if not ids:
            return []

        try:
            return self.client.retrieve(
                collection_name=self.collection_name,
                ids=ids,
                with_payload=True,
                with_vectors=True,
            )
        except UnexpectedResponse as exc:
            logger.exception("Failed to retrieve points from Qdrant.")
            raise VectorStoreOperationException(
                "Failed to retrieve points from Qdrant."
            ) from exc


    def delete(self, ids: list[str]) -> None:
        """Delete points from Qdrant by their IDs."""

        if not ids:
            return

        try:
            self.client.delete(
                collection_name=self.collection_name,
                points_selector=models.PointIdsList(points=ids),
                wait=True,
            )
            logger.info("Successfully deleted %d points.", len(ids))

        except UnexpectedResponse as exc:
            logger.exception("Failed to delete points from Qdrant.")
            raise VectorStoreOperationException(
                "Failed to delete points from Qdrant."
            ) from exc

    def collection_exists(self) -> bool:
        """Check whether the collection exists."""

        try:
            return self.client.collection_exists(
                collection_name=self.collection_name
            )
        except UnexpectedResponse as exc:
            logger.exception("Failed to check collection existence.")
            raise VectorStoreOperationException(
                "Failed to check collection existence."
            ) from exc
        
    def delete_collection(self) -> None:
        """Delete the Qdrant collection."""

        try:
            self.client.delete_collection(
                collection_name=self.collection_name
            )
            logger.info(
                "Collection deleted successfully: %s",
                self.collection_name,
            )
        except UnexpectedResponse as exc:
            logger.exception("Failed to delete collection.")
            raise VectorStoreOperationException(
                "Failed to delete collection."
            ) from exc

    def create_collection(self) -> None:
        """Create the Qdrant collection with dense, sparse and ColBERT vectors."""

        if self.collection_exists():
            logger.info("Collection already exists: %s", self.collection_name)
            return

        try:
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config={
                    "dense": models.VectorParams(
                        size=1024,
                        distance=models.Distance.COSINE,
                    ),
                    "colbert": models.VectorParams(
                        size=1024,
                        distance=models.Distance.COSINE,
                        multivector_config=models.MultiVectorConfig(
                            comparator=models.MultiVectorComparator.MAX_SIM,
                        ),
                    ),
                },
                sparse_vectors_config={
                    "sparse": models.SparseVectorParams(),
                },
            )

            logger.info("Collection created successfully: %s", self.collection_name)

        except UnexpectedResponse as exc:
            logger.exception("Failed to create collection.")
            raise VectorStoreOperationException(
                "Failed to create collection."
            ) from exc

    def create_payload_indexes(self) -> None:
        """Create payload indexes for efficient filtering."""

        indexes = {
            "document_type": models.PayloadSchemaType.KEYWORD,
            "source": models.PayloadSchemaType.KEYWORD,
            "page": models.PayloadSchemaType.INTEGER,
        }

        try:
            for field_name, field_schema in indexes.items():
                self.client.create_payload_index(
                    collection_name=self.collection_name,
                    field_name=field_name,
                    field_schema=field_schema,
                )

            logger.info("Payload indexes created successfully.")

        except UnexpectedResponse as exc:
            logger.exception("Failed to create payload indexes.")
            raise VectorStoreOperationException(
                "Failed to create payload indexes."
            ) from exc

    def count(self) -> int:
        """Return the number of points in the collection."""

        try:
            result = self.client.count(
                collection_name=self.collection_name,
                exact=True,
            )
            return result.count

        except UnexpectedResponse as exc:
            logger.exception("Failed to count points.")
            raise VectorStoreOperationException(
                "Failed to count points."
            ) from exc
    
    def scroll(
        self,
        limit: int = 100,
        offset: str | int | None = None,
    ) -> tuple[list[models.Record], str | int | None]:
        """Scroll through points in the collection."""

        try:
            records, next_offset = self.client.scroll(
                collection_name=self.collection_name,
                limit=limit,
                offset=offset,
                with_payload=True,
                with_vectors=False,
            )

            return records, next_offset

        except UnexpectedResponse as exc:
            logger.exception("Failed to scroll through collection.")
            raise VectorStoreOperationException(
                "Failed to scroll through collection."
            ) from exc

    def upload_points(
        self,
        points: list[VectorPoint],
        batch_size: int = 1,
    ) -> None:
        if not points:
            return

        qdrant_points = [
            self._to_qdrant_point(point)
            for point in points
        ]

        try:
            self.client.upload_points(
                collection_name=self.collection_name,
                points=qdrant_points,
                batch_size=batch_size,
            )

            logger.info(
                "Successfully uploaded %d points.",
                len(qdrant_points),
            )

        except UnexpectedResponse as exc:
            logger.exception("Failed to upload points to Qdrant.")
            raise VectorStoreOperationException(
                "Failed to upload points."
            ) from exc

    from qdrant_client import models

    def search_dense(
        self,
        query_vector: list[float],
        limit: int = 5,
        source: str | None = None,
    ) -> list[models.ScoredPoint]:

        query_filter = None

        if source:
            query_filter = models.Filter(
                must=[
                    models.FieldCondition(
                        key="source",
                        match=models.MatchValue(value=source),
                    )
                ]
            )

        response = self.client.query_points(
            collection_name=self.collection_name,
            query=query_vector,
            using="dense",
            limit=limit,
            query_filter=query_filter,
            with_payload=True,
        )

        return response.points

    
    def search_sparse(
        self,
        query_vector: models.SparseVector,
        limit: int = 5,
    ) -> list[models.ScoredPoint]:
        """Search points using the sparse vector."""

        response = self.client.query_points(
            collection_name=self.collection_name,
            query=query_vector,
            using="sparse",
            limit=limit,
            with_payload=True,
        )

        return response.points

    
    def search_hybrid(
        self,
        dense_vector: list[float],
        sparse_vector: models.SparseVector,
        limit: int = 5,
        prefetch_limit: int = 20,
    ) -> list[models.ScoredPoint]:
        """Search using dense and sparse vectors with RRF fusion."""

        response = self.client.query_points(
            collection_name=self.collection_name,
            prefetch=[
                models.Prefetch(
                    query=dense_vector,
                    using="dense",
                    limit=prefetch_limit,
                ),
                models.Prefetch(
                    query=sparse_vector,
                    using="sparse",
                    limit=prefetch_limit,
                ),
            ],
            query=models.FusionQuery(
                fusion=models.Fusion.RRF,
            ),
            limit=limit,
            with_payload=True,
        )

        return response.points

    
    def search_colbert(
        self,
        query_vectors: list[list[float]],
        limit: int = 5,
    ) -> list[models.ScoredPoint]:
        """Search using ColBERT multi-vector similarity."""
        response = self.client.query_points(
            collection_name=self.collection_name,
            query=query_vectors,
            using="colbert",
            limit=limit,
            with_payload=True,
        )
        return response.points


