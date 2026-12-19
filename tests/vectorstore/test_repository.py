
from unittest.mock import MagicMock
from uuid import uuid4

import httpx
import pytest
from qdrant_client import models
from qdrant_client.http.exceptions import UnexpectedResponse

from app.vectorstore.exceptions import (
    InvalidVectorPointException,
    VectorStoreOperationException,
)
from app.vectorstore.repository import VectorRepository
from app.vectorstore.schemas import VectorPayload, VectorPoint


@pytest.fixture
def client():
    return MagicMock()


@pytest.fixture
def repository(client):
    return VectorRepository(
        client=client,
        collection_name="test_documents",
    )


@pytest.fixture
def vector_point():
    return VectorPoint(
        id=uuid4(),
        dense=[0.1] * 1024,
        sparse={1734: 0.04, 162360: 0.23},
        colbert=[[0.1] * 1024 for _ in range(5)],
        payload=VectorPayload(
            text="Test document",
            source="test.pdf",
            page=1,
            document_type="technical",
        ),
    )


def test_to_qdrant_point(repository, vector_point):
    result = repository._to_qdrant_point(vector_point)

    assert isinstance(result, models.PointStruct)
    assert result.id == vector_point.id
    assert result.vector["dense"] == vector_point.dense
    assert result.vector["sparse"].indices == [1734, 162360]
    assert result.vector["sparse"].values == [0.04, 0.23]
    assert result.vector["colbert"] == vector_point.colbert
    assert result.payload["text"] == "Test document"


def test_to_qdrant_point_missing_sparse(repository, vector_point):
    vector_point.sparse = None

    with pytest.raises(InvalidVectorPointException):
        repository._to_qdrant_point(vector_point)


def test_to_qdrant_point_empty_sparse(repository, vector_point):
    vector_point.sparse = {}

    with pytest.raises(InvalidVectorPointException):
        repository._to_qdrant_point(vector_point)


def test_upsert(repository, client, vector_point):
    repository.upsert([vector_point])

    client.upsert.assert_called_once()

    kwargs = client.upsert.call_args.kwargs

    assert kwargs["collection_name"] == "test_documents"
    assert len(kwargs["points"]) == 1


def test_upsert_empty_list(repository, client):
    repository.upsert([])

    client.upsert.assert_not_called()


def test_upload_points(repository, client, vector_point):
    repository.upload_points([vector_point], batch_size=8)

    client.upload_points.assert_called_once()
    kwargs = client.upload_points.call_args.kwargs

    assert kwargs["collection_name"] == "test_documents"
    assert kwargs["batch_size"] == 8
    assert len(kwargs["points"]) == 1


def test_upload_points_empty_list(repository, client):
    repository.upload_points([])

    client.upload_points.assert_not_called()


def test_get_by_ids(repository, client):
    ids = [uuid4(), uuid4()]
    client.retrieve.return_value = ["record_1", "record_2"]

    result = repository.get_by_ids(ids)

    assert result == ["record_1", "record_2"]

    client.retrieve.assert_called_once_with(
        collection_name="test_documents",
        ids=ids,
        with_payload=True,
        with_vectors=True,
    )


def test_get_by_ids_empty(repository, client):
    result = repository.get_by_ids([])

    assert result == []
    client.retrieve.assert_not_called()


def test_delete(repository, client):
    ids = [uuid4(), uuid4()]

    repository.delete(ids)

    client.delete.assert_called_once()


def test_delete_empty(repository, client):
    repository.delete([])

    client.delete.assert_not_called()


def test_count(repository, client):
    client.count.return_value.count = 42

    result = repository.count()

    assert result == 42


def test_collection_exists(repository, client):
    client.collection_exists.return_value = True

    assert repository.collection_exists() is True


def test_delete_collection(repository, client):
    repository.delete_collection()

    client.delete_collection.assert_called_once_with(
        collection_name="test_documents"
    )


def test_create_collection_already_exists(repository, client):
    client.collection_exists.return_value = True

    repository.create_collection()

    client.create_collection.assert_not_called()


def test_create_collection(repository, client):
    client.collection_exists.return_value = False

    repository.create_collection()

    client.create_collection.assert_called_once()


def test_create_payload_indexes(repository, client):
    repository.create_payload_indexes()

    assert client.create_payload_index.call_count == 3


def test_scroll(repository, client):
    expected_records = ["record_1", "record_2"]
    client.scroll.return_value = (expected_records, None)

    records, next_offset = repository.scroll(limit=2)

    assert records == expected_records
    assert next_offset is None


def test_to_qdrant_point_missing_colbert(repository, vector_point):
    vector_point.colbert = None

    with pytest.raises(InvalidVectorPointException):
        repository._to_qdrant_point(vector_point)


def test_to_qdrant_point_empty_colbert(repository, vector_point):
    vector_point.colbert = []

    with pytest.raises(InvalidVectorPointException):
        repository._to_qdrant_point(vector_point)


def qdrant_error() -> UnexpectedResponse:
    return UnexpectedResponse(
        status_code=500,
        reason_phrase="error",
        content=b"internal error",
        headers=httpx.Headers(),
    )


def test_upsert_wraps_qdrant_error(repository, client, vector_point):
    client.upsert.side_effect = qdrant_error()

    with pytest.raises(
        VectorStoreOperationException,
        match="Failed to upsert points",
    ):
        repository.upsert([vector_point])


def test_retrieve_wraps_qdrant_error(repository, client):
    client.retrieve.side_effect = qdrant_error()

    with pytest.raises(
        VectorStoreOperationException,
        match="Failed to retrieve points",
    ):
        repository.get_by_ids(["point-id"])


def test_upload_points_wraps_qdrant_error(repository, client, vector_point):
    client.upload_points.side_effect = qdrant_error()

    with pytest.raises(VectorStoreOperationException):
        repository.upload_points([vector_point])


def test_delete_wraps_qdrant_error(repository, client):
    client.delete.side_effect = qdrant_error()

    with pytest.raises(
        VectorStoreOperationException,
        match="Failed to delete points",
    ):
        repository.delete(["point-id"])


def test_count_wraps_qdrant_error(repository, client):
    client.count.side_effect = qdrant_error()

    with pytest.raises(VectorStoreOperationException, match="Failed to count"):
        repository.count()


def test_scroll_wraps_qdrant_error(repository, client):
    client.scroll.side_effect = qdrant_error()

    with pytest.raises(
        VectorStoreOperationException,
        match="Failed to scroll",
    ):
        repository.scroll()


def test_search_dense_without_source_has_no_filter(repository, client):
    repository.search_dense(query_vector=[0.1] * 1024, limit=3)

    kwargs = client.query_points.call_args.kwargs
    assert kwargs["using"] == "dense"
    assert kwargs["limit"] == 3
    assert kwargs["query_filter"] is None


def test_search_dense_with_source_filters_on_payload(repository, client):
    repository.search_dense(query_vector=[0.1] * 1024, limit=3, source="ml.pdf")

    query_filter = client.query_points.call_args.kwargs["query_filter"]
    assert query_filter == models.Filter(
        must=[
            models.FieldCondition(
                key="source",
                match=models.MatchValue(value="ml.pdf"),
            )
        ]
    )
