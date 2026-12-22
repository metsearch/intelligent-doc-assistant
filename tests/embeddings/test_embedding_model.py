import numpy as np
import pytest

from app.embeddings import model as embedding_module
from app.embeddings.exceptions import EmbeddingException
from app.embeddings.model import EmbeddingModel


class FakeEmbeddingBackend:
    def __init__(self, model_name: str, use_fp16: bool) -> None:
        self.model_name = model_name
        self.use_fp16 = use_fp16
        self.encode_calls = []

    def encode(
        self,
        texts: list[str],
        batch_size: int,
        max_length: int,
        **kwargs,
    ) -> dict[str, object]:
        self.encode_calls.append((texts, batch_size, max_length))
        return {
            "dense_vecs": np.array([[0.1, 0.2], [0.3, 0.4]]),
            "lexical_weights": [{1734: 0.04}, {162360: 0.23}],
            "colbert_vecs": np.array([[[0.1, 0.2]], [[0.3, 0.4]]]),
        }


def test_embedding_model_initializes_backend(monkeypatch):
    monkeypatch.setattr(embedding_module, "BGEM3FlagModel", FakeEmbeddingBackend)

    model = EmbeddingModel(model_name="test-model", use_fp16=True)

    assert model.model_name == "test-model"
    assert model.model.model_name == "test-model"
    assert model.model.use_fp16 is True


def test_encode_returns_dense_embeddings(monkeypatch):
    monkeypatch.setattr(embedding_module, "BGEM3FlagModel", FakeEmbeddingBackend)
    model = EmbeddingModel(model_name="test-model")

    embeddings = model.encode(["first", "second"], batch_size=4, max_length=128)

    assert embeddings["dense_vecs"].tolist() == [[0.1, 0.2], [0.3, 0.4]]
    assert embeddings["lexical_weights"] == [{1734: 0.04}, {162360: 0.23}]
    assert model.model.encode_calls == [(["first", "second"], 4, 128)]


def test_encode_forwards_representation_flags(monkeypatch):
    monkeypatch.setattr(embedding_module, "BGEM3FlagModel", FakeEmbeddingBackend)
    model = EmbeddingModel(model_name="test-model")

    received = {}

    def spy_encode(texts, **kwargs):
        received.update(kwargs)
        return {"lexical_weights": [{1734: 0.04}]}

    monkeypatch.setattr(model.model, "encode", spy_encode)

    model.encode(["query"], return_dense=False, return_colbert=False)

    assert received["return_dense"] is False
    assert received["return_sparse"] is True
    assert received["return_colbert_vecs"] is False


def test_encode_returns_empty_list_without_calling_backend(monkeypatch):
    monkeypatch.setattr(embedding_module, "BGEM3FlagModel", FakeEmbeddingBackend)
    model = EmbeddingModel(model_name="test-model")

    embeddings = model.encode([])

    assert embeddings == {
        "dense_vecs": [],
        "lexical_weights": [],
        "colbert_vecs": [],
    }
    assert model.model.encode_calls == []


def test_model_load_failure_raises_embedding_exception(monkeypatch):
    def fail_to_load(model_name: str, use_fp16: bool) -> None:
        raise RuntimeError("backend unavailable")

    monkeypatch.setattr(embedding_module, "BGEM3FlagModel", fail_to_load)

    with pytest.raises(
        EmbeddingException,
        match="Failed to load embedding model",
    ) as exc_info:
        EmbeddingModel(model_name="test-model")

    assert isinstance(exc_info.value.__cause__, RuntimeError)


def test_encoding_failure_raises_embedding_exception(monkeypatch):
    monkeypatch.setattr(embedding_module, "BGEM3FlagModel", FakeEmbeddingBackend)
    model = EmbeddingModel(model_name="test-model")

    def fail_to_encode(*args, **kwargs):
        raise RuntimeError("backend unavailable")

    monkeypatch.setattr(model.model, "encode", fail_to_encode)

    with pytest.raises(
        EmbeddingException,
        match="Failed to generate embeddings",
    ) as exc_info:
        model.encode(["text"])

    assert isinstance(exc_info.value.__cause__, RuntimeError)
