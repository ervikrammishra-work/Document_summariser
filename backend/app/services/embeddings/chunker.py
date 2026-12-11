from backend.app.schemas.document import DocumentChunk
from backend.app.services.embeddings.tokenizer import (
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CONTENT_CHUNK_SIZE,
    EmbeddingTokenizerError,
    MiniLMTokenizer,
)


def minilm_recursive_chunk(
    text: str,
    document_id: str,
    document_name: str,
    page_number: int | None = None,
    chunk_size: int = DEFAULT_CONTENT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
    tokenizer: MiniLMTokenizer | None = None,
) -> list[DocumentChunk]:
    mini_lm = tokenizer or MiniLMTokenizer()
    mini_lm.validate_chunk_configuration(chunk_size, chunk_overlap)
    if not text.strip():
        return []

    chunks: list[DocumentChunk] = []
    start = 0
    while start < len(text):
        end = _find_content_limit_end(text, start, chunk_size, mini_lm)
        if end <= start:
            raise EmbeddingTokenizerError("Unable to create a non-empty MiniLM chunk.")

        end = _extend_to_preferred_boundary(text, start, end)
        chunk_text = text[start:end].strip()
        if chunk_text:
            stats = mini_lm.validate_text(chunk_text)
            chunks.append(
                _build_embedding_chunk(
                    text=chunk_text,
                    document_id=document_id,
                    document_name=document_name,
                    page_number=page_number,
                    chunk_index=len(chunks),
                    stats_content_tokens=stats.content_tokens,
                    stats_sequence_tokens=stats.sequence_tokens,
                    tokenizer_name=mini_lm.model_name,
                )
            )

        if end == len(text):
            break

        overlap_start = _find_overlap_start(
            text,
            start,
            end,
            chunk_overlap,
            mini_lm,
        )
        overlap_start = _extend_backward_to_preferred_boundary(
            text,
            start,
            overlap_start,
        )
        start = overlap_start if overlap_start > start else end

    return chunks


def _find_content_limit_end(
    text: str,
    start: int,
    chunk_size: int,
    tokenizer: MiniLMTokenizer,
) -> int:
    low = start + 1
    high = len(text)
    end = start
    while low <= high:
        mid = (low + high) // 2
        if tokenizer.count_content_tokens(text[start:mid]) <= chunk_size:
            end = mid
            low = mid + 1
        else:
            high = mid - 1
    return end


def _extend_to_preferred_boundary(text: str, start: int, end: int) -> int:
    window = text[start:end]
    preferred = max(
        window.rfind("\n\n"),
        window.rfind("\n"),
        window.rfind(". "),
        window.rfind(" "),
    )
    if preferred >= 0:
        boundary = start + preferred
        if boundary > start:
            for separator in ("\n\n", "\n", ". ", " "):
                candidate = start + window.rfind(separator)
                if candidate > start:
                    boundary = candidate + len(separator)
                    break
            if boundary > start:
                return boundary
    return end


def _extend_backward_to_preferred_boundary(
    text: str,
    start: int,
    overlap_start: int,
) -> int:
    window = text[start:overlap_start]
    preferred = max(
        window.rfind("\n\n"),
        window.rfind("\n"),
        window.rfind(". "),
        window.rfind(" "),
    )
    if preferred >= 0:
        candidate = start + preferred
        if candidate > start:
            return candidate
    return overlap_start


def _find_overlap_start(
    text: str,
    window_start: int,
    window_end: int,
    chunk_overlap: int,
    tokenizer: MiniLMTokenizer,
) -> int:
    if chunk_overlap == 0:
        return window_end

    low = window_start
    high = window_end - 1
    overlap_start = window_end
    while low <= high:
        mid = (low + high) // 2
        suffix_tokens = tokenizer.count_content_tokens(text[mid:window_end])
        if suffix_tokens <= chunk_overlap:
            overlap_start = mid
            high = mid - 1
        else:
            low = mid + 1
    return overlap_start


def _build_embedding_chunk(
    text: str,
    document_id: str,
    document_name: str,
    page_number: int | None,
    chunk_index: int,
    stats_content_tokens: int,
    stats_sequence_tokens: int,
    tokenizer_name: str,
) -> DocumentChunk:
    import hashlib

    chunk_id = hashlib.sha256(
        f"{document_id}:embedding_recursive:{chunk_index}:{text}".encode("utf-8")
    ).hexdigest()[:24]
    return DocumentChunk(
        chunk_id=chunk_id,
        document_id=document_id,
        document_name=document_name,
        page_number=page_number,
        chunk_index=chunk_index,
        text=text,
        character_count=len(text),
        token_count=stats_content_tokens,
        chunking_strategy="embedding_recursive",
        tokenizer_name=tokenizer_name,
        content_token_count=stats_content_tokens,
        sequence_token_count=stats_sequence_tokens,
    )
