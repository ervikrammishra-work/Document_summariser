from pathlib import Path

import numpy as np

from backend.app.schemas.document import DocumentChunk
from backend.app.services.vector_store.qdrant_store import QdrantStore, VectorStoreError


def test_qdrant_persists_and_deletes_document(tmp_path: Path) -> None:
    store = QdrantStore(
        path=tmp_path / "qdrant",
        collection_name="test_chunks",
    )
    chunk = DocumentChunk(
        chunk_id="qdrant-test-1",
        document_id="doc-1",
        document_name="sample.txt",
        chunk_index=0,
        text="Persistent semantic chunk.",
        character_count=26,
        token_count=6,
        chunking_strategy="embedding_recursive",
        tokenizer_name="sentence-transformers/all-MiniLM-L6-v2",
        content_token_count=6,
        sequence_token_count=8,
    )
    embedding = np.asarray([[1.0] * 384], dtype=np.float32)

    assert store.upsert_embeddings([chunk], embedding) == 1
    assert store.point_count() == 1

    store.delete_document("doc-1")
    assert store.point_count() == 0
    store.close()


def test_persistent_restart_duplicate_and_reindex(tmp_path: Path) -> None:
    path = tmp_path / "qdrant"
    chunk_old = DocumentChunk(
        chunk_id="reindex-old",
        document_id="doc-reindex",
        document_name="old.txt",
        chunk_index=0,
        text="Old outdated information.",
        character_count=23,
        token_count=4,
        chunking_strategy="embedding_recursive",
    )
    embedding = np.asarray([[1.0] * 384], dtype=np.float32)

    first = QdrantStore(path=path, collection_name="restart_test")
    assert first.upsert_embeddings([chunk_old], embedding) == 1
    assert first.upsert_embeddings([chunk_old], embedding) == 1
    assert first.point_count() == 1
    first.close()

    second = QdrantStore(path=path, collection_name="restart_test")
    assert second.point_count() == 1

    chunk_new = chunk_old.model_copy(update={
        "chunk_id": "reindex-new",
        "text": "Current replacement information.",
    })
    assert second.reindex_document([chunk_new], embedding, "doc-reindex") == 1
    assert second.point_count() == 1
    second.close()


def test_empty_collection_status_and_document_isolation(tmp_path: Path) -> None:
    store = QdrantStore(path=tmp_path / "qdrant", collection_name="status_test")

    status = store.index_status()
    assert status["collection_name"] == "status_test"
    assert status["point_count"] == 0
    assert status["vector_dimension"] == 384

    a = DocumentChunk(
        chunk_id="isolation-a",
        document_id="doc-a",
        document_name="a.txt",
        chunk_index=0,
        text="Document A content.",
        character_count=19,
        token_count=4,
        chunking_strategy="embedding_recursive",
    )
    b = DocumentChunk(
        chunk_id="isolation-b",
        document_id="doc-b",
        document_name="b.txt",
        chunk_index=0,
        text="Document B content.",
        character_count=19,
        token_count=4,
        chunking_strategy="embedding_recursive",
    )
    embedding = np.asarray([[1.0] * 384, [1.0] * 384], dtype=np.float32)
    assert store.upsert_embeddings([a, b], embedding) == 2

    store.delete_document("doc-a")
    assert store.point_count() == 1
    store.delete_document("doc-b")
    assert store.point_count() == 0
    store.close()


def test_indexing_dimension_and_reindex_failure(tmp_path: Path) -> None:
    store = QdrantStore(path=tmp_path / "qdrant", collection_name="failure_test")
    chunk = DocumentChunk(
        chunk_id="failure-1",
        document_id="doc-a",
        document_name="a.txt",
        chunk_index=0,
        text="Failure handling.",
        character_count=17,
        token_count=3,
        chunking_strategy="embedding_recursive",
    )

    try:
        store.upsert_embeddings([chunk], np.asarray([[1.0] * 3], dtype=np.float32))
    except VectorStoreError:
        pass
    else:
        raise AssertionError("Wrong-dimension indexing was accepted.")

    try:
        store.reindex_document(
            [chunk.model_copy(update={"document_id": "doc-b"})],
            np.asarray([[1.0] * 384], dtype=np.float32),
            "doc-a",
        )
    except VectorStoreError:
        pass
    else:
        raise AssertionError("Cross-document reindexing was accepted.")
    store.close()
