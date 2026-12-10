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
