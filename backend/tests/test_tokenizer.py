from backend.app.services.embeddings.chunker import minilm_recursive_chunk
from backend.app.services.embeddings.tokenizer import (
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CONTENT_CHUNK_SIZE,
    EmbeddingTokenizerError,
    MiniLMTokenizer,
)


def test_minilm_configuration_defaults() -> None:
    tokenizer = MiniLMTokenizer()

    assert tokenizer.max_sequence_length == 256
    assert tokenizer.special_token_count == 2
    assert DEFAULT_CONTENT_CHUNK_SIZE == 220
    assert DEFAULT_CHUNK_OVERLAP == 40


def test_invalid_minilm_chunk_configuration() -> None:
    tokenizer = MiniLMTokenizer()

    for chunk_size, overlap in [(0, 0), (220, -1), (220, 220), (255, 40)]:
        try:
            tokenizer.validate_chunk_configuration(chunk_size, overlap)
        except EmbeddingTokenizerError:
            pass
        else:
            raise AssertionError("Invalid MiniLM chunk configuration was accepted.")


def test_oversized_minilm_text_is_rejected() -> None:
    tokenizer = MiniLMTokenizer()
    text = " ".join(["token"] * 300)

    try:
        tokenizer.validate_text(text)
    except EmbeddingTokenizerError:
        pass
    else:
        raise AssertionError("Oversized MiniLM text was accepted.")


def test_embedding_recursive_chunks_are_valid() -> None:
    text = (
        "Document ingestion validates files and extracts text.\n\n"
        "Chunking preserves paragraph boundaries and metadata. "
        "Numerical values and technical terms remain unchanged."
    )

    chunks = minilm_recursive_chunk(
        text,
        document_id="doc-1",
        document_name="sample.txt",
    )

    assert chunks
    assert all(chunk.sequence_token_count <= 256 for chunk in chunks)
    assert all(chunk.content_token_count <= 220 for chunk in chunks)
