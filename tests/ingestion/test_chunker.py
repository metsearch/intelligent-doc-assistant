
import pytest

from app.ingestion.chunker import TokenAwareChunker
from app.ingestion.models import Document
from app.ingestion.tokenizer import DocumentTokenizer


def test_token_aware_chunking():
    tokenizer = DocumentTokenizer()

    document = Document(
        page_content=(
            "Le machine learning permet aux systèmes "
            "d'apprendre automatiquement à partir des données.\n\n"
        ) * 100,
        metadata={
            "source": "test.pdf",
            "page": 1,
        },
    )

    chunker = TokenAwareChunker(
        tokenizer=tokenizer,
        chunk_size=512,
        chunk_overlap=64,
    )

    chunks = chunker.split_document(document)

    assert len(chunks) > 1

    for chunk in chunks:
        assert tokenizer.count_tokens(
            chunk.page_content
        ) <= 512

        assert chunk.metadata["source"] == "test.pdf"
        assert chunk.metadata["token_count"] <= 512


def test_chunk_size_must_be_positive():
    tokenizer = DocumentTokenizer()

    with pytest.raises(
        ValueError,
        match="chunk_size must be greater than zero",
    ):
        TokenAwareChunker(tokenizer=tokenizer, chunk_size=0)


def test_chunk_overlap_must_be_valid():
    tokenizer = DocumentTokenizer()

    with pytest.raises(ValueError, match="Invalid chunk_overlap"):
        TokenAwareChunker(
            tokenizer=tokenizer,
            chunk_size=512,
            chunk_overlap=512,
        )
