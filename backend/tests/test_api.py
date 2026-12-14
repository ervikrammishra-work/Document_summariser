from fastapi.testclient import TestClient

from backend.app.config import settings
from backend.app.main import app


client = TestClient(app)


def test_root() -> None:
    response = client.get("/")

    assert response.status_code == 200
    assert response.json() == {
        "name": settings.app_name,
        "status": "running",
    }


def test_health() -> None:
    response = client.get("/api/health")

    assert response.status_code == 200
    assert response.json() == {
        "application": settings.app_name,
        "version": settings.app_version,
        "status": "running",
    }


def test_document_upload(tmp_path, monkeypatch) -> None:
    from backend.app.api import documents

    monkeypatch.setattr(settings, "upload_dir", tmp_path / "uploads")
    monkeypatch.setattr(documents.pipeline, "processed_dir", tmp_path / "processed")
    documents.pipeline.processed_dir.mkdir(parents=True, exist_ok=True)

    response = client.post(
        "/api/documents/upload",
        params={
            "chunk_size": 20,
            "chunk_overlap": 2,
            "chunking_strategy": "fixed_size",
        },
        files={"file": ("sample.txt", b"First paragraph.\nSecond paragraph.", "text/plain")},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["document_name"] == "sample.txt"
    assert body["file_type"] == "txt"
    assert body["chunk_count"] > 0

    document_id = body["document_id"]
    assert client.get(f"/api/documents/{document_id}").status_code == 200
    assert client.get(f"/api/documents/{document_id}/chunks").status_code == 200


def test_embedding_model_endpoint() -> None:
    response = client.get("/api/embeddings/model")

    assert response.status_code == 200
    body = response.json()
    assert body["embedding_dimension"] == 384
    assert body["effective_max_sequence_length"] == 256


def test_retrieval_endpoint(monkeypatch) -> None:
    from backend.app.api import retrieval

    class FakeSemanticSearch:
        def search(self, query: str, top_k: int, document_id: str | None):
            assert query == "How is text extracted?"
            assert top_k == 3
            assert document_id is None
            return []

    monkeypatch.setattr(retrieval, "semantic_search", FakeSemanticSearch())
    response = client.post(
        "/api/retrieval/search",
        json={
            "query": "How is text extracted?",
            "top_k": 3,
        },
    )

    assert response.status_code == 200
    assert response.json() == []


def test_retrieval_request_accepts_hybrid_configuration(monkeypatch) -> None:
    from backend.app.api import retrieval

    class FakeHybrid:
        def search(self, **kwargs):
            assert kwargs["strategy"] == "hybrid"
            assert kwargs["dense_candidate_k"] == 20
            assert kwargs["sparse_candidate_k"] == 20
            assert kwargs["fusion_top_k"] == 15
            return type("Response", (), {"model_dump": lambda self: {"strategy": "hybrid", "results": []}})()

    monkeypatch.setattr(retrieval, "hybrid_retriever", FakeHybrid())
    response = client.post(
        "/api/retrieval/search",
        json={
            "query": "primary key",
            "top_k": 5,
            "retrieval_strategy": "hybrid",
            "dense_candidate_k": 20,
            "sparse_candidate_k": 20,
            "fusion_top_k": 15,
            "reranking_enabled": False,
        },
    )

    assert response.status_code == 200


def test_retrieval_request_rejects_unknown_strategy() -> None:
    response = client.post(
        "/api/retrieval/search",
        json={
            "query": "primary key",
            "retrieval_strategy": "unknown",
        },
    )

    assert response.status_code == 422


def test_vector_store_status_endpoint() -> None:
    response = client.get("/api/vector-store/status")

    assert response.status_code == 200
    body = response.json()
    assert body["collection_name"] == "documind_chunks"
    assert body["vector_dimension"] == 384
    assert isinstance(body["point_count"], int)
