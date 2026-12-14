from fastapi import APIRouter, HTTPException

from backend.app.config import settings
from backend.app.schemas.retrieval import RetrievalRequest, RetrievalResult
from backend.app.services.retrieval.semantic import SemanticSearch
from backend.app.services.vector_store.instance import get_qdrant_store
from backend.app.services.retrieval.bm25 import BM25Retriever
from backend.app.services.retrieval.instance import bm25_retriever
from backend.app.services.retrieval.hybrid import HybridRetrievalError, HybridRetriever


router = APIRouter(prefix="/api/retrieval", tags=["retrieval"])
store = get_qdrant_store()
semantic_search: SemanticSearch | None = None
hybrid_retriever: HybridRetriever | None = None


@router.post("/search")
def search(request: RetrievalRequest) -> list[RetrievalResult] | dict[str, object]:
    global semantic_search, hybrid_retriever
    if semantic_search is None:
        semantic_search = SemanticSearch(store=store)
    if hybrid_retriever is None:
        hybrid_retriever = HybridRetriever(
            semantic_search=semantic_search,
            bm25_retriever=bm25_retriever,
            store=store,
            rrf_k=settings.rrf_k,
        )

    try:
        if request.retrieval_strategy == "dense":
            if request.document_ids:
                return semantic_search.search(
                    query=request.query,
                    top_k=request.top_k,
                    document_ids=request.document_ids,
                )
            return semantic_search.search(
                query=request.query,
                top_k=request.top_k,
                document_id=request.document_id,
            )
        response = hybrid_retriever.search(
            query=request.query,
            top_k=request.top_k,
            dense_candidate_k=request.dense_candidate_k,
            sparse_candidate_k=request.sparse_candidate_k,
            fusion_top_k=request.fusion_top_k,
            document_id=request.document_id,
            document_ids=request.document_ids,
            strategy=request.retrieval_strategy,
        )
        return response.model_dump()
    except (ValueError, HybridRetrievalError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
