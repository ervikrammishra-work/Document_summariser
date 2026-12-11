from fastapi import APIRouter

from backend.app.config import settings
from backend.app.schemas.retrieval import RetrievalRequest, RetrievalResult
from backend.app.services.retrieval.semantic import SemanticSearch
from backend.app.services.vector_store.instance import get_qdrant_store


router = APIRouter(prefix="/api/retrieval", tags=["retrieval"])
store = get_qdrant_store()
semantic_search: SemanticSearch | None = None


@router.post("/search", response_model=list[RetrievalResult])
def search(request: RetrievalRequest) -> list[RetrievalResult]:
    global semantic_search
    if semantic_search is None:
        semantic_search = SemanticSearch(store=store)
    return semantic_search.search(
        query=request.query,
        top_k=request.top_k,
        document_id=request.document_id,
    )
