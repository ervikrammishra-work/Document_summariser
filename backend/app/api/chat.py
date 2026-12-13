from fastapi import APIRouter, HTTPException

from backend.app.api.retrieval import semantic_search
from backend.app.api.retrieval import store
from backend.app.config import settings
from backend.app.schemas.chat import BaselineChatRequest, RAGChatRequest
from backend.app.services.generation.baseline import BaselineResponse, run_baseline
from backend.app.services.generation.llm_client import LLMConfigurationError, LLMError
from backend.app.services.generation.rag_pipeline import RAGPipeline, RAGResponse
from backend.app.services.retrieval.semantic import SemanticSearch


router = APIRouter(prefix="/api/chat", tags=["chat"])


@router.post("/baseline", response_model=BaselineResponse)
def baseline(request: BaselineChatRequest) -> BaselineResponse:
    try:
        return run_baseline(request.question, request.history)
    except LLMConfigurationError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except LLMError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc


@router.post("/rag", response_model=RAGResponse)
def rag(request: RAGChatRequest) -> RAGResponse:
    search = semantic_search or SemanticSearch(store=store)
    try:
        return RAGPipeline(search).answer(
            question=request.question,
            document_ids=request.document_ids,
            top_k=request.top_k or settings.rag_top_k,
            score_threshold=request.score_threshold,
            history=request.history,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except LLMConfigurationError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except LLMError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
