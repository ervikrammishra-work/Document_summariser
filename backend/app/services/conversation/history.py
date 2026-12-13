from backend.app.config import settings
from backend.app.schemas.chat import ChatHistoryMessage
from backend.app.services.generation.llm_client import ChatHistoryItem


def to_llm_history(history: list[ChatHistoryMessage]) -> list[ChatHistoryItem]:
    limited = history[-(settings.chat_history_max_turns * 2):]
    return [ChatHistoryItem(role=item.role, content=item.content) for item in limited]
