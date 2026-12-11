from backend.app.schemas.document import DocumentChunk
from backend.app.services.embeddings.model import LocalEmbeddingModel
from backend.app.services.embeddings.service import EmbeddingService


def test_real_model_generates_valid_embeddings() -> None:
    model = LocalEmbeddingModel()
    service = EmbeddingService(model=model, batch_size=2)
    chunk = DocumentChunk(
        chunk_id="embedding-test-1",
        document_id="doc-1",
        document_name="sample.txt",
        chunk_index=0,
        text="Document ingestion preserves text and metadata.",
        character_count=48,
        token_count=8,
        chunking_strategy="embedding_recursive",
    )

    embeddings, chunk_ids = service.generate_embeddings([chunk])

    assert embeddings.shape == (1, 384)
    assert embeddings.dtype.kind == "f"
    assert chunk_ids == ["embedding-test-1"]
