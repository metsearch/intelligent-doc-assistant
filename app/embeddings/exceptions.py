from app.core.exceptions import ApplicationException


class EmbeddingException(ApplicationException):
    """Raised when loading a model or generating embeddings fails."""