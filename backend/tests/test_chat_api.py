from fastapi.testclient import TestClient

from backend.app.main import app


client = TestClient(app)


def test_baseline_endpoint_without_key(monkeypatch) -> None:
    from backend.app import config

    monkeypatch.setattr(config.settings, "groq_api_key", None)
    response = client.post("/api/chat/baseline", json={"question": "What is a database?"})
    assert response.status_code == 503
    assert "GROQ_API_KEY" in response.json()["detail"]


def test_rag_endpoint_missing_evidence(monkeypatch) -> None:
    from backend.app.api import chat

    class EmptySearch:
        last_query_embedding_latency = 0.0
        last_retrieval_latency = 0.0

        def search(self, **kwargs):
            return []

    monkeypatch.setattr(chat, "semantic_search", EmptySearch())
    response = client.post("/api/chat/rag", json={"question": "What is defined?"})
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "insufficient_evidence"
    assert body["answer"]
