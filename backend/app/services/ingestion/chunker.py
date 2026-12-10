import hashlib

import tiktoken
from langchain_text_splitters import RecursiveCharacterTextSplitter

from backend.app.schemas.document import DocumentChunk, ExtractedSection


TOKEN_ENCODING = "cl100k_base"
_TOKENIZER = tiktoken.get_encoding(TOKEN_ENCODING)


class ChunkConfigurationError(ValueError):
    """Raised when chunk size or overlap is invalid."""


def validate_chunk_configuration(chunk_size: int, chunk_overlap: int) -> None:
    if chunk_size <= 0:
        raise ChunkConfigurationError("Chunk size must be greater than zero.")
    if chunk_overlap < 0:
        raise ChunkConfigurationError("Chunk overlap must be non-negative.")
    if chunk_overlap >= chunk_size:
        raise ChunkConfigurationError("Chunk overlap must be smaller than chunk size.")


def count_tokens(text: str) -> int:
    return len(_TOKENIZER.encode(text))


def fixed_size_chunk(
    text: str,
    chunk_size: int,
    chunk_overlap: int,
    document_id: str,
    document_name: str,
    page_number: int | None = None,
) -> list[DocumentChunk]:
    validate_chunk_configuration(chunk_size, chunk_overlap)
    if not text.strip():
        return []

    chunks: list[DocumentChunk] = []
    start = 0
    while start < len(text):
        end = _find_token_limit_end(text, start, chunk_size)
        chunk_text = text[start:end].strip()
        if chunk_text:
            chunks.append(
                _build_chunk(
                    chunk_text,
                    document_id,
                    document_name,
                    page_number,
                    len(chunks),
                    "fixed_size",
                )
            )
        if end == len(text):
            break
        overlap_start = _find_token_overlap_start(text, start, end, chunk_overlap)
        start = overlap_start if overlap_start > start else end
    return chunks


def _find_token_limit_end(text: str, start: int, chunk_size: int) -> int:
    low = start + 1
    high = len(text)
    end = len(text)
    while low <= high:
        mid = (low + high) // 2
        if count_tokens(text[start:mid]) <= chunk_size:
            end = mid
            low = mid + 1
        else:
            high = mid - 1
    return end


def _find_token_overlap_start(
    text: str,
    window_start: int,
    window_end: int,
    chunk_overlap: int,
) -> int:
    if chunk_overlap == 0:
        return window_end

    low = window_start
    high = window_end - 1
    overlap_start = window_end
    while low <= high:
        mid = (low + high) // 2
        suffix_tokens = count_tokens(text[mid:window_end])
        if suffix_tokens <= chunk_overlap:
            overlap_start = mid
            high = mid - 1
        else:
            low = mid + 1
    return overlap_start


def recursive_chunk(
    text: str,
    chunk_size: int,
    chunk_overlap: int,
    document_id: str,
    document_name: str,
    page_number: int | None = None,
) -> list[DocumentChunk]:
    validate_chunk_configuration(chunk_size, chunk_overlap)
    if not text.strip():
        return []

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=count_tokens,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    text_chunks = splitter.split_text(text)

    return [
        _build_chunk(
            chunk_text,
            document_id,
            document_name,
            page_number,
            index,
            "recursive",
        )
        for index, chunk_text in enumerate(text_chunks)
        if chunk_text.strip()
    ]


def chunk_sections(
    sections: list[ExtractedSection],
    chunk_size: int,
    chunk_overlap: int,
    strategy: str,
) -> list[DocumentChunk]:
    validate_chunk_configuration(chunk_size, chunk_overlap)
    if strategy not in {"fixed_size", "recursive"}:
        raise ChunkConfigurationError(
            "Chunking strategy must be 'fixed_size' or 'recursive'."
        )

    chunks: list[DocumentChunk] = []
    for section in sections:
        chunker = fixed_size_chunk if strategy == "fixed_size" else recursive_chunk
        section_chunks = chunker(
            section.extracted_text,
            chunk_size,
            chunk_overlap,
            section.document_id,
            section.document_name,
            section.page_number,
        )
        for chunk in section_chunks:
            chunk.chunk_index = len(chunks)
            chunks.append(chunk)
    return chunks


def _build_chunk(
    text: str,
    document_id: str,
    document_name: str,
    page_number: int | None,
    chunk_index: int,
    strategy: str,
) -> DocumentChunk:
    identity = f"{document_id}:{strategy}:{chunk_index}:{page_number}:{text}"
    chunk_id = hashlib.sha256(identity.encode("utf-8")).hexdigest()[:24]
    return DocumentChunk(
        chunk_id=chunk_id,
        document_id=document_id,
        document_name=document_name,
        page_number=page_number,
        chunk_index=chunk_index,
        text=text,
        character_count=len(text),
        token_count=count_tokens(text),
        chunking_strategy=strategy,
    )
