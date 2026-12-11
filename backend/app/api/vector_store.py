from fastapi import APIRouter

from backend.app.services.vector_store.instance import get_qdrant_store


router = APIRouter(prefix="/api/vector-store", tags=["vector-store"])


@router.get("/status")
def vector_store_status() -> dict[str, object]:
    return get_qdrant_store().index_status()
