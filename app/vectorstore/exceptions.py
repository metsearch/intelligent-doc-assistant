class VectorStoreException(Exception):
    """Base exception for vector store operations."""


class CollectionNotFoundException(VectorStoreException):
    """Raised when a collection does not exist."""


class CollectionAlreadyExistsException(VectorStoreException):
    """Raised when a collection already exists."""


class VectorStoreConnectionException(VectorStoreException):
    """Raised when connection to the vector store fails."""


class VectorStoreOperationException(VectorStoreException):
    """Raised when a vector store operation fails."""


class InvalidVectorPointException(VectorStoreException):
    """Raised when a vector point is invalid."""