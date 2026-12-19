
import logging

from qdrant_client import QdrantClient

from app.core.config import settings

logger = logging.getLogger(__name__)


def create_qdrant_client() -> QdrantClient:
    """Create and return a Qdrant client."""

    logger.info("Connecting to Qdrant: %s", settings.QDRANT_URL)

    client = QdrantClient(
        url=settings.QDRANT_URL,
        api_key=settings.QDRANT_API_KEY,
    )

    logger.info("Qdrant client initialized successfully")

    return client
