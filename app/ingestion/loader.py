import logging
from pathlib import Path

import pymupdf

from app.ingestion.exceptions import (
    DocumentExtractionException,
    DocumentNotFoundException,
    UnsupportedDocumentException,
)
from app.ingestion.models import Document

logger = logging.getLogger(__name__)


class PDFLoader:

    def load(self, file_path: str) -> list[Document]:

        path = Path(file_path)

        if not path.exists():
            raise DocumentNotFoundException(
                f"Document not found: {path}"
            )

        if path.suffix.lower() != ".pdf":
            raise UnsupportedDocumentException(
                f"Unsupported file format: {path.suffix}"
            )

        documents = []

        try:
            with pymupdf.open(path) as pdf:

                total_pages = len(pdf)

                for page_number, page in enumerate(pdf, start=1):

                    text = page.get_text("text").strip()

                    if not text:
                        logger.warning(
                            "Empty page detected: %s",
                            page_number
                        )
                        continue

                    documents.append(
                        Document(
                            page_content=text,
                            metadata={
                                "source": path.name,
                                "page": page_number,
                                "total_pages": total_pages
                            }
                        )
                    )

            logger.info(
                "Successfully extracted %s pages from %s",
                len(documents),
                path.name
            )

            return documents

        except DocumentExtractionException:
            raise

        except Exception as exc:
            logger.exception(
                "PDF extraction failed: %s",
                path
            )

            raise DocumentExtractionException(
                f"Failed to extract document: {path}"
            ) from exc