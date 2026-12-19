import pytest

from app.generation.context_builder import ContextBuilder
from app.retrieval.schemas import RetrievedChunk


class WordCounter:
    """1 token per whitespace-separated word: predictable budgets in tests."""

    def count_tokens(self, text: str) -> int:
        return len(text.split())


def chunk(chunk_id: str, text: str, page: int | None = 1) -> RetrievedChunk:
    return RetrievedChunk(
        id=chunk_id, text=text, source="ml.pdf", page=page, score=0.0
    )


def test_formats_numbered_headers_in_input_order():
    builder = ContextBuilder(WordCounter(), max_tokens=100, max_chunks=5)

    result = builder.build([chunk("a", "alpha text", page=3), chunk("b", "beta", page=None)])

    assert [c.id for c in result.chunks] == ["a", "b"]
    assert result.context.startswith("[1] Source: ml.pdf, page 3\nalpha text")
    assert "[2] Source: ml.pdf\nbeta" in result.context


def test_respects_max_chunks_and_drops_duplicates():
    builder = ContextBuilder(WordCounter(), max_tokens=100, max_chunks=2)

    result = builder.build([chunk("a", "x"), chunk("a", "x"), chunk("b", "y"), chunk("c", "z")])

    assert [c.id for c in result.chunks] == ["a", "b"]


def test_skips_chunk_over_budget_but_keeps_smaller_following_one():
    builder = ContextBuilder(WordCounter(), max_tokens=13, max_chunks=5)
    # header "[n] Source: ml.pdf, page 1" = 5 words
    big = chunk("big", "w " * 20)
    small = chunk("small", "tiny")

    result = builder.build([chunk("a", "one"), big, small])

    assert [c.id for c in result.chunks] == ["a", "small"]
    assert result.token_count <= 13
    assert "[2] Source" in result.context  # renumbered after the skip


def test_empty_input():
    result = ContextBuilder(WordCounter()).build([])

    assert result.chunks == []
    assert result.context == ""
    assert result.token_count == 0


def test_rejects_invalid_limits():
    with pytest.raises(ValueError):
        ContextBuilder(WordCounter(), max_tokens=0)
