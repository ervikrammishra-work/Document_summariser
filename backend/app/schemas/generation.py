from enum import Enum
from typing import Literal

from pydantic import BaseModel, Field


class RAGAnswerStatus(str, Enum):
    answered = "answered"
    insufficient_evidence = "insufficient_evidence"
    clarification_required = "clarification_required"


class StructuredRAGAnswer(BaseModel):
    answer: str = Field(min_length=1)
    status: RAGAnswerStatus
    source_ids: list[str]


class TokenUsage(BaseModel):
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None


class GenerationResult(BaseModel):
    content: str
    model: str
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None
    generation_latency: float
    finish_reason: str | None = None
