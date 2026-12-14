from typing import Literal

from pydantic import BaseModel, Field

from backend.app.schemas.document import DocumentChunk


class RetrievalRequest(BaseModel):
    query: str = Field(min_length=1)
    top_k: int = Field(default=5, ge=1, le=100)
    document_id: str | None = None
    document_ids: list[str] | None = None
    retrieval_strategy: Literal["dense", "bm25", "hybrid", "hybrid_reranked"] = "dense"
    dense_candidate_k: int = Field(default=20, ge=1, le=100)
    sparse_candidate_k: int = Field(default=20, ge=1, le=100)
    fusion_top_k: int = Field(default=15, ge=1, le=100)
    reranking_enabled: bool = True


class RetrievalResult(BaseModel):
    chunk: DocumentChunk
    score: float


class FusedRetrievalResult(BaseModel):
    chunk: DocumentChunk
    fused_score: float
    dense_rank: int | None = None
    sparse_rank: int | None = None
    dense_score: float | None = None
    sparse_score: float | None = None
