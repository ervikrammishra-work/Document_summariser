from pathlib import Path

import numpy as np
import json

from backend.app.schemas.document import DocumentChunk
from backend.app.services.embeddings.model import EmbeddingModelError
from backend.app.services.retrieval.similarity import (
    cosine_similarity,
    hit_rate_at,
    precision_at,
    reciprocal_rank,
    recall_at,
)
from backend.app.services.retrieval.semantic import SemanticSearch
from backend.app.services.vector_store.qdrant_store import QdrantStore


def test_cosine_similarity() -> None:
    left = np.asarray([1.0, 0.0], dtype=np.float32)
    right = np.asarray([1.0, 0.0], dtype=np.float32)

    assert cosine_similarity(left, right) == 1.0


def test_semantic_search_document_filter(tmp_path: Path) -> None:
    store = QdrantStore(path=tmp_path / "qdrant", collection_name="retrieval_test")
    chunks = [
        DocumentChunk(
            chunk_id="search-1",
            document_id="doc-a",
            document_name="a.txt",
            chunk_index=0,
            text="Document ingestion extracts PDF, DOCX and TXT text.",
            character_count=54,
            token_count=12,
            chunking_strategy="embedding_recursive",
            tokenizer_name="sentence-transformers/all-MiniLM-L6-v2",
            content_token_count=12,
            sequence_token_count=14,
        ),
        DocumentChunk(
            chunk_id="search-2",
            document_id="doc-b",
            document_name="b.txt",
            chunk_index=0,
            text="The vector database stores semantic embeddings.",
            character_count=49,
            token_count=8,
            chunking_strategy="embedding_recursive",
            tokenizer_name="sentence-transformers/all-MiniLM-L6-v2",
            content_token_count=8,
            sequence_token_count=10,
        ),
    ]
    from backend.app.services.embeddings.service import EmbeddingService

    embeddings_service = EmbeddingService(batch_size=2)
    embeddings, _ = embeddings_service.generate_embeddings(chunks)
    store.upsert_embeddings(chunks, embeddings)

    search = SemanticSearch(
        store=store,
        model=embeddings_service.model,
        tokenizer=embeddings_service.tokenizer,
    )
    results = search.search(
        "How does document text extraction work?",
        top_k=5,
        document_id="doc-a",
    )

    assert results
    assert all(result.chunk.document_id == "doc-a" for result in results)
    store.close()


def test_retrieval_benchmark_dataset_is_valid() -> None:
    benchmark_path = Path(__file__).resolve().parents[2] / "datasets" / "retrieval_benchmark.json"
    benchmark = json.loads(benchmark_path.read_text(encoding="utf-8"))
    chunk_ids = {chunk["chunk_id"] for chunk in benchmark["chunks"]}

    assert benchmark["chunks"]
    assert benchmark["queries"]
    for case in benchmark["queries"]:
        assert case["query"].strip()
        assert set(case["relevant_chunk_ids"]).issubset(chunk_ids)
        assert case["annotation_status"] == "preliminary_unverified"

    categories = {
        "direct_factual": 8,
        "paraphrased": 8,
        "technical_terminology": 5,
        "numerical": 4,
        "challenging_overlap": 5,
    }
    actual = {}
    for case in benchmark["queries"]:
        actual[case["category"]] = actual.get(case["category"], 0) + 1
    assert actual == categories
    assert len(benchmark["queries"]) >= 30
    assert benchmark["annotation_status"] == "preliminary_unverified_ai_generated"


def test_manual_retrieval_metrics_examples() -> None:
    ranked = ["A", "B", "C", "D", "E"]
    relevant = ["C", "E"]

    assert precision_at(ranked, relevant, 3) == 1.0 / 3.0
    assert recall_at(ranked, relevant, 3) == 1.0 / 2.0
    assert hit_rate_at(ranked, relevant, 3) == 1.0
    assert reciprocal_rank(ranked, relevant, ) == 1.0 / 3.0

    assert precision_at(["A", "B"], ["C", "E"], 2) == 0.0
    assert recall_at(["A", "B"], ["C", "E"], 2) == 0.0
    assert hit_rate_at(["A", "B"], ["C", "E"], 2) == 0.0
    assert reciprocal_rank(["A", "B"], ["C", "E"]) == 0.0


def test_cosine_similarity_edge_cases() -> None:
    try:
        cosine_similarity(
            np.asarray([1.0, 0.0]),
            np.asarray([1.0, 0.0, 0.0]),
        )
    except ValueError:
        pass
    else:
        raise AssertionError("Shape mismatch was accepted.")

    try:
        cosine_similarity(np.asarray([0.0, 0.0]), np.asarray([1.0, 0.0]))
    except ValueError:
        pass
    else:
        raise AssertionError("Zero-vector cosine was accepted.")


def test_invalid_retrieval_inputs(tmp_path: Path) -> None:
    store = QdrantStore(path=tmp_path / "qdrant", collection_name="invalid_test")
    search = SemanticSearch(store=store)

    try:
        search.search("", top_k=5)
    except EmbeddingModelError:
        pass
    else:
        raise AssertionError("Empty query was accepted.")

    try:
        search.search("valid text", top_k=101)
    except EmbeddingModelError:
        pass
    else:
        raise AssertionError("Oversized top_k was accepted.")

    try:
        search.search("token " * 300, top_k=5)
    except EmbeddingModelError:
        pass
    else:
        raise AssertionError("Oversized query was accepted.")

    assert search.search("valid text", top_k=5) == []
    store.close()
