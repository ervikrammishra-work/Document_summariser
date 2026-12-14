from pathlib import Path
from uuid import NAMESPACE_URL, uuid5

import numpy as np
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    MatchValue,
    PointStruct,
    VectorParams,
)

from backend.app.schemas.document import DocumentChunk


class VectorStoreError(ValueError):
    """Raised when vector-store operations cannot be completed safely."""


class QdrantStore:
    def __init__(
        self,
        path: str | Path = "data/qdrant",
        collection_name: str = "documind_chunks",
        vector_dimension: int = 384,
    ) -> None:
        self.path = Path(path)
        self.path.mkdir(parents=True, exist_ok=True)
        self.collection_name = collection_name
        self.vector_dimension = vector_dimension
        self.client = QdrantClient(path=str(self.path))
        self.ensure_collection()

    def ensure_collection(self) -> None:
        if self.client.collection_exists(self.collection_name):
            collection = self.client.get_collection(self.collection_name)
            vectors = collection.config.params.vectors
            size = getattr(vectors, "size", None)
            if size is not None and size != self.vector_dimension:
                raise VectorStoreError(
                    f"Existing collection dimension {size} does not match "
                    f"{self.vector_dimension}."
                )
            return

        self.client.create_collection(
            collection_name=self.collection_name,
            vectors_config=VectorParams(
                size=self.vector_dimension,
                distance=Distance.COSINE,
            ),
        )

    def upsert_embeddings(
        self,
        chunks: list[DocumentChunk],
        embeddings: np.ndarray,
    ) -> int:
        if len(chunks) != embeddings.shape[0]:
            raise VectorStoreError(
                "Chunk count does not match embedding row count."
            )
        if embeddings.shape[1] != self.vector_dimension:
            raise VectorStoreError(
                f"Expected {self.vector_dimension} dimensions, "
                f"received {embeddings.shape[1]}."
            )

        points = [
            PointStruct(
                id=str(uuid5(NAMESPACE_URL, chunk.chunk_id)),
                vector=embedding.astype(float).tolist(),
                payload={
                    "chunk_id": chunk.chunk_id,
                    "document_id": chunk.document_id,
                    "document_name": chunk.document_name,
                    "page_number": chunk.page_number,
                    "chunk_index": chunk.chunk_index,
                    "text": chunk.text,
                    "character_count": chunk.character_count,
                    "token_count": chunk.token_count,
                    "chunking_strategy": chunk.chunking_strategy,
                    "tokenizer_name": chunk.tokenizer_name,
                    "content_token_count": chunk.content_token_count,
                    "sequence_token_count": chunk.sequence_token_count,
                },
            )
            for chunk, embedding in zip(chunks, embeddings)
        ]

        if not points:
            return 0
        self.client.upsert(
            collection_name=self.collection_name,
            points=points,
            wait=True,
        )
        return len(points)

    def delete_document(self, document_id: str) -> None:
        self.client.delete(
            collection_name=self.collection_name,
            points_selector=Filter(
                must=[
                    FieldCondition(
                        key="document_id",
                        match=MatchValue(value=document_id),
                    )
                ]
            ),
            wait=True,
        )

    def point_count(self) -> int:
        result = self.client.count(
            collection_name=self.collection_name,
            exact=True,
        )
        return int(result.count)

    def scroll_chunks(
        self,
        document_ids: list[str] | None = None,
    ) -> list[DocumentChunk]:
        query_filter = None
        if document_ids:
            from qdrant_client.models import MatchAny

            query_filter = Filter(
                must=[
                    FieldCondition(
                        key="document_id",
                        match=MatchAny(any=list(dict.fromkeys(document_ids))),
                    )
                ]
            )

        chunks: list[DocumentChunk] = []
        next_offset = None
        while True:
            response = self.client.scroll(
                collection_name=self.collection_name,
                scroll_filter=query_filter,
                limit=256,
                offset=next_offset,
                with_payload=True,
                with_vectors=False,
            )
            points, next_offset = response
            for point in points:
                if point.payload is not None:
                    chunks.append(DocumentChunk.model_validate(point.payload))
            if next_offset is None:
                break
        return chunks

    def reindex_document(
        self,
        chunks: list[DocumentChunk],
        embeddings: np.ndarray,
        document_id: str,
    ) -> int:
        if not chunks:
            raise VectorStoreError("Cannot reindex an empty chunk list.")
        if any(chunk.document_id != document_id for chunk in chunks):
            raise VectorStoreError("All reindex chunks must belong to the selected document.")
        self.delete_document(document_id)
        return self.upsert_embeddings(chunks, embeddings)

    def index_status(self) -> dict[str, object]:
        collection = self.client.get_collection(self.collection_name)
        vectors = collection.config.params.vectors
        dimension = getattr(vectors, "size", None)
        return {
            "collection_name": self.collection_name,
            "vector_dimension": dimension,
            "point_count": self.point_count(),
            "status": str(collection.status),
        }

    def close(self) -> None:
        self.client.close()
