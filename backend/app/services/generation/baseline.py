import time

from pydantic import BaseModel

from backend.app.prompts.baseline import BASELINE_SYSTEM_PROMPT
from backend.app.services.conversation.history import to_llm_history
from backend.app.services.generation.llm_client import GroqLLMClient
from backend.app.schemas.chat import ChatHistoryMessage
from backend.app.schemas.generation import TokenUsage


class BaselineResponse(BaseModel):
    question: str
    answer: str
    pipeline_name: str = "baseline_llm"
    grounded_in_documents: bool = False
    model: str
    token_usage: TokenUsage
    generation_latency: float
    total_latency: float


def run_baseline(
    question: str,
    history: list[ChatHistoryMessage] | None = None,
    llm: GroqLLMClient | None = None,
) -> BaselineResponse:
    started = time.perf_counter()
    if not question.strip():
        raise ValueError("Question cannot be empty.")
    if len(question) > 4000:
        raise ValueError("Question exceeds 4000 characters.")
    client = llm or GroqLLMClient()
    result = client.generate(
        system_instructions=BASELINE_SYSTEM_PROMPT,
        user_message=question,
        history=to_llm_history(history or []),
    )
    elapsed = time.perf_counter() - started
    return BaselineResponse(
        question=question,
        answer=result.content,
        model=result.model,
        token_usage=TokenUsage(
            prompt_tokens=result.prompt_tokens,
            completion_tokens=result.completion_tokens,
            total_tokens=result.total_tokens,
        ),
        generation_latency=result.generation_latency,
        total_latency=elapsed,
    )
