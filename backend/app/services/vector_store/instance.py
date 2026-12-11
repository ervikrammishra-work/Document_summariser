from backend.app.config import settings
from backend.app.services.vector_store.qdrant_store import QdrantStore


store: QdrantStore | None = None


def get_qdrant_store() -> QdrantStore:
    global store
    if store is None:
        store = QdrantStore(
            path=settings.qdrant_path,
            collection_name=settings.qdrant_collection_name,
            vector_dimension=settings.embedding_dimension,
        )
    return store
