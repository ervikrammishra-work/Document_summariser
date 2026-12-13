from pydantic import BaseModel, Field

from backend.app.schemas.generation import RAGAnswerStatus


class ChatHistoryMessage(BaseModel):
    role: str = Field(pattern="^(user|assistant)$")
    content: str = Field(min_length=1)


class BaselineChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000)
    history: list[ChatHistoryMessage] = Field(default_factory=list)


class RAGChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000)
    document_ids: list[str] | None = None
    top_k: int | None = Field(default=None, ge=1, le=100)
    score_threshold: float | None = Field(default=None, ge=-1, le=1)
    history: list[ChatHistoryMessage] = Field(default_factory=list)


class SourceCitation(BaseModel):
    source_id: str
    document_id: str
    document_name: str
    page_number: int | None = None
    chunk_id: str
    excerpt: str
    retrieval_score: float
