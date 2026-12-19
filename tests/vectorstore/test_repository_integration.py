
from uuid import uuid4

import pytest

from app.vectorstore.client import create_qdrant_client
from app.vectorstore.repository import VectorRepository
from app.vectorstore.schemas import VectorPayload, VectorPoint


@pytest.fixture
def integration_repository():
    client = create_qdrant_client()
    collection_name = f"test_documents_{uuid4().hex}"

    repository = VectorRepository(
        client=client,
        collection_name=collection_name,
    )

    repository.create_collection()
    repository.create_payload_indexes()

    yield repository

    repository.delete_collection()
    client.close()


def test_full_vector_lifecycle(integration_repository):
    point_id = uuid4()

    point = VectorPoint(
        id=point_id,
        dense=[0.1] * 1024,
        sparse={1734: 0.04, 162360: 0.23},
        colbert=[[0.1] * 1024 for _ in range(5)],
        payload=VectorPayload(
            text="Les dépenses informatiques ont augmenté.",
            source="rapport.pdf",
            page=1,
            document_type="financial",
        ),
    )

    # Insert
    integration_repository.upsert([point])

    # Count
    assert integration_repository.count() == 1

    # Retrieve
    records = integration_repository.get_by_ids([point_id])

    assert len(records) == 1
    assert records[0].payload["text"] == (
        "Les dépenses informatiques ont augmenté."
    )

    # Scroll
    records, next_offset = integration_repository.scroll(limit=10)

    assert len(records) == 1

    # Delete
    integration_repository.delete([point_id])

    assert integration_repository.count() == 0
