from backend.app.config import settings
from backend.app.prompts.query_rewrite import QUERY_REWRITE_PROMPT
from backend.app.services.generation.llm_client import ChatHistoryItem, GroqLLMClient


def rewrite_query(
    question: str,
    history: list[ChatHistoryItem],
    llm: GroqLLMClient | None = None,
) -> str:
    if not history:
        return question
    client = llm or GroqLLMClient()
    result = client.generate(
        system_instructions=QUERY_REWRITE_PROMPT,
        user_message=f"Latest question: {question}",
        history=history,
    )
    rewritten = result.content.strip().strip("\"")
    return rewritten or question
