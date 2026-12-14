from pathlib import Path

from backend.app.schemas.document import DocumentChunk
from backend.app.schemas.retrieval import RetrievalResult
from backend.app.services.retrieval.bm25 import BM25Retriever
from backend.app.services.retrieval.hybrid import HybridRetriever


def make_chunk(chunk_id: str, document_id: str, text: str) -> DocumentChunk:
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


def make_result(chunk_id: str, document_id: str, text: str, score: float) -> RetrievalResult:
    return RetrievalResult(
        chunk=make_chunk(chunk_id, document_id, text),
        score=score,
    )


class FakeDense:
    def __init__(self, results: list[RetrievalResult], error: Exception | None = None) -> None:
        self.results = results
        self.error = error

    def search(self, **kwargs):
        if self.error:
            raise self.error
        document_ids = kwargs.get("document_ids")
        if document_ids:
            return [item for item in self.results if item.chunk.document_id in document_ids]
        return self.results


def test_hybrid_document_isolation_and_stable_ids() -> None:
    dense = FakeDense([
        make_result("A", "doc-a", "database key", 0.9),
        make_result("B", "doc-b", "database key", 0.8),
    ])
    bm25 = BM25Retriever()
    bm25.build_index([
        make_chunk("A", "doc-a", "database key"),
        make_chunk("B", "doc-b", "database key"),
        make_chunk("C", "doc-a", "database key"),
    ])
    hybrid = HybridRetriever(dense, bm25)

    response = hybrid.search(
        "database key",
        top_k=5,
        document_id="doc-a",
        strategy="hybrid",
    )

    assert all(item.chunk.document_id == "doc-a" for item in response.results)
    assert {item.chunk.chunk_id for item in response.results} == {"A", "C"}
    assert response.dense_retrieval_latency >= 0
    assert response.sparse_retrieval_latency >= 0
    assert response.fusion_latency >= 0
    assert response.total_retrieval_latency >= 0


def test_hybrid_deterministic_ranking_and_duplicate_removal() -> None:
    dense = FakeDense([
        make_result("A", "doc-a", "primary key", 0.95),
        make_result("B", "doc-a", "foreign key", 0.80),
    ])
    bm25 = BM25Retriever()
    bm25.build_index([
        make_chunk("B", "doc-a", "primary key foreign key"),
        make_chunk("A", "doc-a", "primary key"),
    ])
    hybrid = HybridRetriever(dense, bm25)

    first = hybrid.search("primary key", top_k=5, strategy="hybrid")
    second = hybrid.search("primary key", top_k=5, strategy="hybrid")

    assert [item.chunk.chunk_id for item in first.results] == [
        item.chunk.chunk_id for item in second.results
    ]
    assert len({item.chunk.chunk_id for item in first.results}) == len(first.results)


def test_hybrid_empty_and_individual_retriever_failure() -> None:
    bm25 = BM25Retriever()
    empty = HybridRetriever(FakeDense([]), bm25)
    response = empty.search("missing query", top_k=5, strategy="hybrid")
    assert response.results == []

    failed = HybridRetriever(
        FakeDense([], RuntimeError("dense unavailable")),
        bm25,
    )
    try:
        failed.search("key", top_k=5, strategy="hybrid")
    except RuntimeError as exc:
        assert "Dense retriever failed" in str(exc)
    else:
        raise AssertionError("Dense retriever failure was hidden.")


def test_bm25_stale_index_reindex_and_deletion() -> None:
    bm25 = BM25Retriever()
    old = make_chunk("old", "doc-a", "outdated primary key")
    bm25.build_index([old])
    assert bm25.search("outdated", top_k=5)[0].chunk.chunk_id == "old"

    replacement = make_chunk("new", "doc-a", "current foreign key")
    bm25.refresh(
        [
            chunk
            for chunk in bm25.active_chunks()
            if chunk.document_id != "doc-a"
        ]
        + [replacement]
    )
    assert bm25.search("outdated", top_k=5) == []
    assert bm25.search("foreign", top_k=5)[0].chunk.chunk_id == "new"

    bm25.refresh(
        [
            chunk
            for chunk in bm25.active_chunks()
            if chunk.document_id != "doc-a"
        ]
    )
    assert bm25.search("foreign", top_k=5) == []
