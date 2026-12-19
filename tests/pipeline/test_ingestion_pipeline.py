from unittest.mock import MagicMock

import numpy as np

from app.ingestion.models import Document
from app.pipeline.ingestion_pipeline import IngestionPipeline


def test_ingest_builds_and_upserts_vector_points():
    loader = MagicMock()
    chunker = MagicMock()
    embedding_model = MagicMock()
    vector_repository = MagicMock()

    loader.load.return_value = [
        Document(
            page_content="Machine learning text",
            metadata={"source": "test.pdf", "page": 1},
        )
    ]
    chunker.split_documents.return_value = [
        Document(
            page_content="Machine learning text",
            metadata={"source": "test.pdf", "page": 1},
        )
    ]
    embedding_model.encode.return_value = {
        "dense_vecs": np.array([[0.1] * 1024]),
        "lexical_weights": [{1734: 0.04, 162360: 0.23}],
        "colbert_vecs": np.array([[[0.1] * 1024 for _ in range(5)]]),
    }

    pipeline = IngestionPipeline(
        loader=loader,
        chunker=chunker,
        embedding_model=embedding_model,
        vector_repository=vector_repository,
        embedding_batch_size=4,
        upload_batch_size=8,
    )

    count = pipeline.ingest("test.pdf")

    assert count == 1
    loader.load.assert_called_once_with("test.pdf")
    chunker.split_documents.assert_called_once()
    embedding_model.encode.assert_called_once_with(
        ["Machine learning text"],
        batch_size=4,
    )
    vector_repository.upload_points.assert_called_once()
    uploaded_points = vector_repository.upload_points.call_args.args[0]

    assert len(uploaded_points) == 1
    assert uploaded_points[0].payload.text == "Machine learning text"
    assert uploaded_points[0].dense == [0.1] * 1024
    assert vector_repository.upload_points.call_args.kwargs == {
        "batch_size": 8,
    }


def test_ingest_processes_chunks_in_embedding_batches():
    loader = MagicMock()
    chunker = MagicMock()
    embedding_model = MagicMock()
    vector_repository = MagicMock()

    chunks = [
        Document(
            page_content=f"Chunk {index}",
            metadata={"source": "test.pdf", "page": 1},
        )
        for index in range(5)
    ]

    loader.load.return_value = chunks
    chunker.split_documents.return_value = chunks

    embedding_model.encode.side_effect = [
        {
            "dense_vecs": np.array([[0.1] * 1024 for _ in range(2)]),
            "lexical_weights": [{1734: 0.04} for _ in range(2)],
            "colbert_vecs": np.array(
                [[[0.1] * 1024 for _ in range(5)] for _ in range(2)]
            ),
        },
        {
            "dense_vecs": np.array([[0.2] * 1024 for _ in range(2)]),
            "lexical_weights": [{162360: 0.23} for _ in range(2)],
            "colbert_vecs": np.array(
                [[[0.2] * 1024 for _ in range(5)] for _ in range(2)]
            ),
        },
        {
            "dense_vecs": np.array([[0.3] * 1024]),
            "lexical_weights": [{7: 0.12}],
            "colbert_vecs": np.array([[[0.3] * 1024 for _ in range(5)]]),
        },
    ]

    pipeline = IngestionPipeline(
        loader=loader,
        chunker=chunker,
        embedding_model=embedding_model,
        vector_repository=vector_repository,
        embedding_batch_size=2,
        upload_batch_size=1,
    )

    count = pipeline.ingest("test.pdf")

    assert count == 5
    assert embedding_model.encode.call_count == 3
    assert vector_repository.upload_points.call_count == 3


def test_ingest_returns_zero_when_no_chunks_are_generated():
    loader = MagicMock()
    chunker = MagicMock()
    embedding_model = MagicMock()
    vector_repository = MagicMock()

    loader.load.return_value = [Document(page_content="Page text")]
    chunker.split_documents.return_value = []

    pipeline = IngestionPipeline(
        loader=loader,
        chunker=chunker,
        embedding_model=embedding_model,
        vector_repository=vector_repository,
    )

    count = pipeline.ingest("test.pdf")

    assert count == 0
    embedding_model.encode.assert_not_called()
    vector_repository.upload_points.assert_not_called()
