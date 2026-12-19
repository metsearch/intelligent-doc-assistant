import pymupdf
import pytest

from app.ingestion.exceptions import (
    DocumentExtractionException,
    DocumentNotFoundException,
    UnsupportedDocumentException,
)
from app.ingestion.loader import PDFLoader


def test_load_missing_document(tmp_path):
    loader = PDFLoader()

    with pytest.raises(DocumentNotFoundException, match="Document not found"):
        loader.load(tmp_path / "missing.pdf")


def test_load_unsupported_format(tmp_path):
    file_path = tmp_path / "document.txt"
    file_path.write_text("Not a PDF", encoding="utf-8")

    with pytest.raises(UnsupportedDocumentException, match="Unsupported file format"):
        PDFLoader().load(file_path)


def test_load_extracts_pdf_pages(tmp_path):
    file_path = tmp_path / "document.pdf"
    pdf = pymupdf.open()
    page = pdf.new_page()
    page.insert_text((72, 72), "Premier paragraphe")
    pdf.save(file_path)
    pdf.close()

    documents = PDFLoader().load(file_path)

    assert len(documents) == 1
    assert documents[0].page_content == "Premier paragraphe"
    assert documents[0].metadata == {
        "source": "document.pdf",
        "page": 1,
        "total_pages": 1,
    }


def test_load_skips_empty_pages(tmp_path):
    file_path = tmp_path / "empty.pdf"
    pdf = pymupdf.open()
    pdf.new_page()
    pdf.save(file_path)
    pdf.close()

    documents = PDFLoader().load(file_path)

    assert documents == []


def test_load_rejects_corrupted_pdf(tmp_path):
    file_path = tmp_path / "corrupted.pdf"
    file_path.write_bytes(b"not a pdf")

    with pytest.raises(DocumentExtractionException, match="Failed to extract document"):
        PDFLoader().load(file_path)
