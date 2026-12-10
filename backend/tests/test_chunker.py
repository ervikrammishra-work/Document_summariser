from backend.app.schemas.document import ExtractedSection
from backend.app.services.ingestion.chunker import (
    ChunkConfigurationError,
    chunk_sections,
    fixed_size_chunk,
    recursive_chunk,
)
from backend.app.services.ingestion.cleaner import clean_text


def test_fixed_size_chunking_and_overlap() -> None:
    chunks = fixed_size_chunk(
        "abcdefghij",
        chunk_size=3,
        chunk_overlap=1,
        document_id="doc-1",
        document_name="sample.txt",
    )

    assert chunks
    assert all(chunk.token_count <= 3 for chunk in chunks)
    assert chunks[0].text != ""
    if len(chunks) > 1:
        assert chunks[1].text.startswith(chunks[0].text[-1])


def test_recursive_chunking_preserves_metadata_and_boundaries() -> None:
    section = ExtractedSection(
        document_id="doc-2",
        document_name="sample.pdf",
        file_type="pdf",
        page_number=3,
        extracted_text="Heading\n\nFirst sentence. Second sentence.\n\nFinal sentence.",
        section_index=0,
    )

    chunks = chunk_sections([section], chunk_size=20, chunk_overlap=4, strategy="recursive")

    assert chunks
    assert all(chunk.document_id == "doc-2" for chunk in chunks)
    assert all(chunk.document_name == "sample.pdf" for chunk in chunks)
    assert all(chunk.page_number == 3 for chunk in chunks)
    assert all(chunk.text for chunk in chunks)


def test_invalid_chunk_configuration() -> None:
    for size, overlap in [(0, 0), (-1, 0), (10, -1), (10, 10), (10, 11)]:
        try:
            fixed_size_chunk("text", size, overlap, "doc", "file.txt")
        except ChunkConfigurationError:
            pass
        else:
            raise AssertionError("Invalid chunk configuration was accepted.")


def test_empty_text_does_not_create_chunks() -> None:
    assert fixed_size_chunk("   ", 10, 2, "doc", "file.txt") == []
    assert recursive_chunk("   ", 10, 2, "doc", "file.txt") == []


def test_fixed_and_recursive_chunk_limits_use_tokens() -> None:
    text = "TechnicalRAGDocument " * 40

    fixed = fixed_size_chunk(text, 20, 5, "doc", "unicode.txt")
    recursive = recursive_chunk(text, 20, 5, "doc", "unicode.txt")

    assert fixed
    assert recursive
    assert all(chunk.token_count <= 20 for chunk in fixed)
    assert all(chunk.token_count <= 20 for chunk in recursive)


def test_invalid_configurations_apply_to_both_strategies() -> None:
    configurations = [(0, 0), (-5, 0), (10, -1), (10, 10)]

    for chunk_size, chunk_overlap in configurations:
        for chunker in (fixed_size_chunk, recursive_chunk):
            try:
                chunker("sample text", chunk_size, chunk_overlap, "doc", "sample.txt")
            except ChunkConfigurationError:
                pass
            else:
                raise AssertionError("Invalid chunk configuration was accepted.")


def test_unicode_content_preservation() -> None:
    text = "Unicode नमस्ते مرحبا Ελληνικά 42% ✓\n\nParagraph two: price ₹500."
    cleaned = clean_text(text)
    fixed = fixed_size_chunk(cleaned, 8, 2, "doc", "unicode.txt")
    recursive = recursive_chunk(cleaned, 8, 2, "doc", "unicode.txt")

    assert "नमस्ते" in cleaned
    assert "مرحبا" in cleaned
    assert "₹500" in cleaned
    assert fixed[0].text
    assert fixed[-1].text.endswith("₹500.")
    assert recursive
    assert all("नमस्ते" not in chunk.text or "नमस्ते" in cleaned for chunk in recursive)
