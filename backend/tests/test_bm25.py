from backend.app.schemas.document import DocumentChunk
from backend.app.services.retrieval.bm25 import BM25Retriever, tokenize


def make_chunk(
    chunk_id: str,
    document_id: str,
    text: str,
) -> DocumentChunk:
    return DocumentChunk(
        chunk_id=chunk_id,
        document_id=document_id,
        document_name=f"{document_id}.txt",
        page_number=None,
        chunk_index=0,
        text=text,
        character_count=len(text),
        token_count=len(text.split()),
        chunking_strategy="embedding_recursive",
        tokenizer_name="sentence-transformers/all-MiniLM-L6-v2",
        content_token_count=len(text.split()),
        sequence_token_count=len(text.split()) + 2,
    )


def test_tokenization_preserves_numbers_acronyms_and_compound_terms() -> None:
    assert tokenize("Use SKU-123 in DB_2 for REST/API.") == [
        "use",
        "sku-123",
        "in",
        "db_2",
        "for",
        "rest",
        "api",
    ]


def test_bm25_idf_and_empty_corpus() -> None:
    retriever = BM25Retriever()
    assert retriever.build_index([]) == 0
    assert retriever.search("primary key") == []

    chunks = [
        make_chunk("1", "doc-a", "Primary key is a unique identifier."),
        make_chunk("2", "doc-b", "Foreign key references another table."),
    ]
    retriever.build_index(chunks)

    assert retriever.calculate_idf("primary") > 0
    assert retriever.calculate_idf("missing") == 0


def test_bm25_search_filtering_and_deterministic_ranking() -> None:
    retriever = BM25Retriever()
    chunks = [
        make_chunk("b", "doc-b", "database database database key"),
        make_chunk("a", "doc-a", "database key"),
        make_chunk("c", "doc-a", "database key key"),
    ]
    retriever.build_index(chunks)

    filtered = retriever.search("database key", top_k=20, document_ids=["doc-a"])
    assert all(result.chunk.document_id == "doc-a" for result in filtered)
    assert [result.chunk.chunk_id for result in filtered] == ["c", "a"]

    all_results = retriever.search("database key", top_k=20)
    assert all_results


def test_bm25_document_length_normalization_and_out_of_vocabulary() -> None:
    retriever = BM25Retriever(k1=1.5, b=0.75)
    chunks = [
        make_chunk("short", "doc-a", "primary primary"),
        make_chunk("long", "doc-b", "primary " + " ".join(["filler"] * 20)),
    ]
    retriever.build_index(chunks)

    assert retriever.score_document(
        tokenize("primary"),
        "short",
    ) > retriever.score_document(
        tokenize("primary"),
        "long",
    )
    assert retriever.search("unknownterm") == []
