from fastapi import APIRouter, HTTPException

from backend.app.config import settings
from backend.app.schemas.document import DocumentChunk
from backend.app.schemas.embedding import EmbeddingBatchResult, EmbeddingModelInfo
from backend.app.services.embeddings.chunker import minilm_recursive_chunk
from backend.app.services.embeddings.service import EmbeddingService
from backend.app.services.ingestion.pipeline import IngestionPipeline
from backend.app.services.vector_store.instance import get_qdrant_store
from backend.app.services.retrieval.instance import bm25_retriever


router = APIRouter(prefix="/api/embeddings", tags=["embeddings"])
pipeline = IngestionPipeline(settings.processed_dir)
store = get_qdrant_store()
embedding_service: EmbeddingService | None = None


@router.get("/model", response_model=EmbeddingModelInfo)
def embedding_model_info() -> EmbeddingModelInfo:
    return EmbeddingModelInfo(
        model_name=settings.embedding_model_name,
        embedding_dimension=settings.embedding_dimension,
        effective_max_sequence_length=settings.embedding_max_sequence_length,
        tokenizer_type="BERT WordPiece",
        device=settings.embedding_device,
    )


@router.post("/index/{document_id}", response_model=EmbeddingBatchResult)
def index_document(document_id: str) -> EmbeddingBatchResult:
    document = pipeline.get_document(document_id)
    if document is None:
        raise HTTPException(status_code=404, detail="Document not found.")

    embedding_chunks: list[DocumentChunk] = []
    for payload in document["chunks"]:
        source = DocumentChunk.model_validate(payload)
        embedding_chunks.extend(
            minilm_recursive_chunk(
                source.text,
                source.document_id,
                source.document_name,
                source.page_number,
                chunk_size=settings.embedding_chunk_size,
                chunk_overlap=settings.embedding_chunk_overlap,
            )
        )

    global embedding_service
    if embedding_service is None:
        embedding_service = EmbeddingService(batch_size=settings.embedding_batch_size)

    if not embedding_chunks:
        store.delete_document(document_id)
        bm25_retriever.refresh(
            [
                chunk
                for chunk in bm25_retriever.active_chunks()
                if chunk.document_id != document_id
            ]
        )
        return EmbeddingBatchResult(
            document_id=document_id,
            embedding_count=0,
            embedding_dimension=settings.embedding_dimension,
            normalized=True,
        )

    embeddings, _ = embedding_service.generate_embeddings(embedding_chunks)
    indexed_count = store.reindex_document(
        embedding_chunks,
        embeddings,
        document_id,
    )
    bm25_retriever.refresh(
        [
            chunk
            for chunk in bm25_retriever.active_chunks()
            if chunk.document_id != document_id
        ]
        + embedding_chunks
    )
    return EmbeddingBatchResult(
        document_id=document_id,
        embedding_count=indexed_count,
        embedding_dimension=settings.embedding_dimension,
        normalized=True,
    )


@router.delete("/index/{document_id}")
def remove_document_index(document_id: str) -> dict[str, str]:
    if pipeline.get_document(document_id) is None:
        raise HTTPException(status_code=404, detail="Document not found.")
    store.delete_document(document_id)
    bm25_retriever.refresh(
        [
            chunk
            for chunk in bm25_retriever.active_chunks()
            if chunk.document_id != document_id
        ]
    )
    return {
        "document_id": document_id,
        "status": "removed",
    }
