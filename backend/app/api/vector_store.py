from fastapi import APIRouter

from backend.app.services.vector_store.instance import get_qdrant_store
from backend.app.services.retrieval.instance import bm25_retriever


router = APIRouter(prefix="/api/vector-store", tags=["vector-store"])


@router.get("/status")
def vector_store_status() -> dict[str, object]:
    status = get_qdrant_store().index_status()
    status.update(bm25_retriever.index_status())
    return status
