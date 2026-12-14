from backend.app.schemas.document import DocumentChunk
from backend.app.schemas.retrieval import RetrievalResult
from backend.app.services.retrieval.fusion import reciprocal_rank_fusion


def make_result(chunk_id: str, score: float = 1.0) -> RetrievalResult:
    text = f"Evidence for {chunk_id}"
    return RetrievalResult(
        chunk=DocumentChunk(
            chunk_id=chunk_id,
            document_id="doc-a",
            document_name="a.txt",
            page_number=None,
            chunk_index=0,
            text=text,
            character_count=len(text),
            token_count=3,
            chunking_strategy="embedding_recursive",
            tokenizer_name="sentence-transformers/all-MiniLM-L6-v2",
            content_token_count=3,
            sequence_token_count=5,
        ),
        score=score,
    )


def test_rrf_manual_scores() -> None:
    dense = [make_result("A", 0.9), make_result("B", 0.8), make_result("C", 0.7)]
    sparse = [make_result("B", 0.6), make_result("D", 0.5), make_result("A", 0.4)]

    fused = reciprocal_rank_fusion([dense, sparse], k=60)
    by_id = {item.chunk.chunk_id: item for item in fused}

    assert abs(by_id["A"].fused_score - (1 / 61 + 1 / 63)) < 1e-12
    assert abs(by_id["B"].fused_score - (1 / 62 + 1 / 61)) < 1e-12
    assert by_id["A"].dense_rank == 1
    assert by_id["A"].sparse_rank == 3
    assert by_id["A"].dense_score == 0.9
    assert by_id["A"].sparse_score == 0.4


def test_rrf_duplicate_chunks_and_one_based_ranks() -> None:
    fused = reciprocal_rank_fusion(
        [
            [make_result("A"), make_result("A"), make_result("B")],
            [make_result("B")],
        ],
        k=0,
    )

    by_id = {item.chunk.chunk_id: item for item in fused}
    assert set(by_id) == {"A", "B"}
    assert by_id["A"].dense_rank == 1
    assert by_id["A"].fused_score == 1.0
    assert by_id["B"].dense_rank == 2
    assert by_id["B"].sparse_rank == 1


def test_rrf_empty_lists_and_deterministic_tie_breaking() -> None:
    assert reciprocal_rank_fusion([], k=60) == []
    assert reciprocal_rank_fusion([[], []], k=60) == []

    fused = reciprocal_rank_fusion(
        [[make_result("B")], [make_result("A")]],
        k=60,
    )
    assert [item.chunk.chunk_id for item in fused] == ["A", "B"]


def test_rrf_rejects_negative_k() -> None:
    try:
        reciprocal_rank_fusion([[make_result("A")]], k=-1)
    except ValueError:
        pass
    else:
        raise AssertionError("Negative RRF k was accepted.")
