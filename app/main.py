import logging

from app.core.logging import setup_logging
from app.ingestion.chunker import TokenAwareChunker
from app.ingestion.loader import PDFLoader
from app.ingestion.tokenizer import DocumentTokenizer

setup_logging()

logger = logging.getLogger(__name__)

def main():

    loader = PDFLoader()
    tokenizer = DocumentTokenizer()
    chunker = TokenAwareChunker(tokenizer=tokenizer, chunk_size=512, chunk_overlap=64)
    
    try:
        documents = loader.load(
            "data/articles/025116_1_5.0077734.pdf"
        )

        logger.info(
            "Loaded %s documents",
            len(documents)
        )

        chunks = chunker.split_documents(documents)
        logger.info(
            "Split into %s chunks",
            len(chunks)
        )

        for chunk in chunks:
            logger.info(
                "Chunk text=%s page=%s index=%s token_count=%s",
                chunk.page_content[:50],
                chunk.metadata.get("page", "unknown"),
                chunk.metadata.get("chunk_index", "unknown"),
                chunk.metadata.get("token_count", "unknown"),
            )

        if not chunks:
            logger.info("No chunks generated")

    except Exception:
        logger.exception("Application execution failed")
        raise


if __name__ == "__main__":
    main()