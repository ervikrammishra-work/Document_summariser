import numpy as np

from backend.app.schemas.document import DocumentChunk
from backend.app.services.embeddings.model import (
    EmbeddingModelError,
    LocalEmbeddingModel,
)
from backend.app.services.embeddings.tokenizer import MiniLMTokenizer


class EmbeddingService:
    def __init__(
        self,
        model: LocalEmbeddingModel | None = None,
        tokenizer: MiniLMTokenizer | None = None,
        batch_size: int = 32,
    ) -> None:
        self.model = model or LocalEmbeddingModel()
        self.tokenizer = tokenizer or MiniLMTokenizer()
        self.batch_size = batch_size

    def generate_embeddings(
        self,
        chunks: list[DocumentChunk],
    ) -> tuple[np.ndarray, list[str]]:
        if not chunks:
            raise EmbeddingModelError("Cannot embed an empty chunk list.")

        texts: list[str] = []
        chunk_ids: list[str] = []
        for chunk in chunks:
            if not chunk.text.strip():
                raise EmbeddingModelError(
                    f"Chunk {chunk.chunk_id} contains no embedding text."
                )
            stats = self.tokenizer.validate_text(chunk.text)
            texts.append(chunk.text)
            chunk_ids.append(chunk.chunk_id)

        embeddings = self.model.encode(
            texts,
            batch_size=self.batch_size,
            normalize=True,
        )

        if embeddings.shape[0] != len(chunks):
            raise EmbeddingModelError(
                "Embedding row count does not match the chunk count."
            )
        if embeddings.shape[1] != self.model.dimension:
            raise EmbeddingModelError(
                f"Expected {self.model.dimension} dimensions, "
                f"received {embeddings.shape[1]}."
            )
        if not np.isfinite(embeddings).all():
            raise EmbeddingModelError("Embeddings contain NaN or infinite values.")
        if embeddings.shape[1] != 384:
            raise EmbeddingModelError(
                f"Expected 384-dimensional embeddings, received {embeddings.shape[1]}."
            )

        return embeddings, chunk_ids

    def index_chunks(
        self,
        store,
        chunks: list[DocumentChunk],
    ) -> int:
        embeddings, _ = self.generate_embeddings(chunks)
        return store.upsert_embeddings(chunks, embeddings)
