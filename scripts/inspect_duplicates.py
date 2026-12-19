import logging
from collections import defaultdict

from app.vectorstore.client import create_qdrant_client
from app.vectorstore.collections import CollectionName

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def main() -> None:
    client = create_qdrant_client()
    collection = CollectionName.ML_ARTICLES.value

    # Collection statistics
    info = client.get_collection(collection)

    logger.info("Total points: %s", info.points_count)

    # Retrieve all points using pagination
    offset = None
    duplicates = defaultdict(list)

    while True:
        points, next_offset = client.scroll(
            collection_name=collection,
            limit=100,
            offset=offset,
            with_payload=True,
            with_vectors=False,
        )

        for point in points:
            payload = point.payload or {}

            text = payload.get("text", "")

            key = (
                payload.get("source"),
                payload.get("page"),
                text.strip(),
            )

            duplicates[key].append(str(point.id))

        if next_offset is None:
            break

        offset = next_offset

    # Display exact duplicate contents
    duplicate_groups = {
        key: ids
        for key, ids in duplicates.items()
        if len(ids) > 1
    }

    logger.info("Duplicate groups: %d", len(duplicate_groups))

    for (source, page, text), ids in duplicate_groups.items():
        logger.warning(
            "Duplicate chunks | Source: %s | Page: %s | IDs: %s",
            source,
            page,
            ids,
        )
        logger.info("Text: %s", text[:200])


if __name__ == "__main__":
    main()