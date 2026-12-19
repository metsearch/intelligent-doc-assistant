from unittest.mock import MagicMock

import numpy as np

from app.retrieval.dense import DenseRetriever


def make_retriever():
    embedding_model = MagicMock()
    embedding_model.encode.return_value = {"dense_vecs": np.zeros((1, 1024))}
    repository = MagicMock()
    repository.search_dense.return_value = []
    return DenseRetriever(embedding_model, repository), repository


def test_dense_search_passes_source_to_repository():
    retriever, repository = make_retriever()

    retriever.search("what is pca?", limit=4, source="ml.pdf")

    kwargs = repository.search_dense.call_args.kwargs
    assert kwargs["source"] == "ml.pdf"
    assert kwargs["limit"] == 4


def test_dense_search_without_source_defaults_to_none():
    retriever, repository = make_retriever()

    retriever.search("what is pca?")

    assert repository.search_dense.call_args.kwargs["source"] is None
