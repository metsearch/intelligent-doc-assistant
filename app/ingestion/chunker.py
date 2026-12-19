
import logging

from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.ingestion.exceptions import DocumentChunkingException
from app.ingestion.models import Document
from app.ingestion.tokenizer import DocumentTokenizer

logger = logging.getLogger(__name__)


class TokenAwareChunker:
    def __init__(
        self,
        tokenizer: DocumentTokenizer,
        chunk_size: int = 512,
        chunk_overlap: int = 64,
    ) -> None:
        if chunk_size <= 0:
            raise ValueError("chunk_size must be greater than zero")

        if chunk_overlap < 0 or chunk_overlap >= chunk_size:
            raise ValueError("Invalid chunk_overlap")

        self.tokenizer = tokenizer
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=tokenizer.count_tokens,
            separators=["\n\n", "\n", ". ", " ", ""],
            keep_separator=True,
        )

    def split_document(
        self,
        document: Document,
    ) -> list[Document]:
        if not document.page_content.strip():
            return []

        try:
            chunks_text = self.splitter.split_text(
                document.page_content
            )

            chunks = []

            for index, chunk_text in enumerate(chunks_text):
                token_count = self.tokenizer.count_tokens(chunk_text)

                chunks.append(
                    Document(
                        page_content=chunk_text,
                        metadata={
                            **document.metadata,
                            "chunk_index": index,
                            "token_count": token_count,
                        },
                    )
                )

        except Exception as exc:
            source = document.metadata.get("source", "unknown")
            logger.exception("Chunking failed for document %s", source)
            raise DocumentChunkingException(
                f"Failed to chunk document: {source}"
            ) from exc

        logger.info(
            "Generated %d chunks from document %s",
            len(chunks),
            document.metadata.get("source", "unknown"),
        )

        return chunks

    def split_documents(
        self,
        documents: list[Document],
    ) -> list[Document]:
        chunks = []

        for document in documents:
            chunks.extend(self.split_document(document))

        return chunks
