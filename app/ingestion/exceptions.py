from app.core.exceptions import ApplicationException


class DocumentException(ApplicationException):
    """Base exception for document processing."""


class DocumentNotFoundException(DocumentException):
    """Raised when a document does not exist."""


class UnsupportedDocumentException(DocumentException):
    """Raised when the document format is unsupported."""


class DocumentExtractionException(DocumentException):
    """Raised when document extraction fails."""


class DocumentChunkingException(DocumentException):
    """Raised when document chunking fails."""