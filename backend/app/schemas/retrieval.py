from pydantic import BaseModel, Field

from backend.app.schemas.document import DocumentChunk


class RetrievalRequest(BaseModel):
    query: str = Field(min_length=1)
    top_k: int = Field(default=5, ge=1, le=100)
    document_id: str | None = None


class RetrievalResult(BaseModel):
    chunk: DocumentChunk
    score: float
