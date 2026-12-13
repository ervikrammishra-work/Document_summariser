from dataclasses import dataclass

import tiktoken

from backend.app.schemas.retrieval import RetrievalResult


@dataclass(frozen=True)
class ContextChunk:
    source_id: str
    result: RetrievalResult


@dataclass(frozen=True)
class ContextBuildResult:
    text: str
    source_ids: list[str]
    source_map: dict[str, RetrievalResult]
    included: list[str]
    excluded: list[str]
    estimated_token_count: int


def _count_tokens(text: str) -> int:
    return len(tiktoken.get_encoding("cl100k_base").encode(text))


def build_context(
    retrieved: list[RetrievalResult],
    context_token_budget: int = 3000,
) -> ContextBuildResult:
    if context_token_budget <= 512:
        raise ValueError("Context token budget must reserve at least 512 tokens.")

    evidence_budget = context_token_budget - 512
    included: list[str] = []
    excluded: list[str] = []
    source_ids: list[str] = []
    source_map: dict[str, RetrievalResult] = {}
    formatted: list[str] = []
    seen_text: set[str] = set()
    used = 0

    for result in retrieved:
        chunk = result.chunk
        normalized = " ".join(chunk.text.split())
        if normalized in seen_text:
            excluded.append(chunk.chunk_id)
            continue
        seen_text.add(normalized)

        source_id = f"S{len(source_ids) + 1}"
        page = str(chunk.page_number) if chunk.page_number is not None else "Not provided"
        block = (
            f"SOURCE: [{source_id}]\n"
            f"DOCUMENT: {chunk.document_name}\n"
            f"PAGE: {page}\n"
            "CONTENT:\n"
            f"{chunk.text}\n"
        )
        block_tokens = _count_tokens(block)
        if used + block_tokens > evidence_budget:
            excluded.append(chunk.chunk_id)
            continue

        used += block_tokens
        source_ids.append(source_id)
        source_map[source_id] = result
        included.append(chunk.chunk_id)
        formatted.append(block)

    text = "\n".join(formatted) if formatted else "NO_DOCUMENT_EVIDENCE"
    return ContextBuildResult(
        text=text,
        source_ids=source_ids,
        source_map=source_map,
        included=included,
        excluded=excluded,
        estimated_token_count=_count_tokens(text),
    )
