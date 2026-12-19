class RetrievalException(Exception):
    """Base exception for retrieval operations."""


class DenseRetrievalException(RetrievalException):
    """Exception raised during dense retrieval."""


class SparseRetrievalException(RetrievalException):
    """Exception raised during sparse retrieval."""


class ColBERTSearchException(RetrievalException):
    """Exception raised during ColBERT retrieval."""


class HybridRetrievalException(RetrievalException):
    """Exception raised during hybrid retrieval."""