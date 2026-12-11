from qdrant_client.models import FieldCondition, Filter, MatchValue

from backend.app.schemas.document import DocumentChunk
from backend.app.schemas.retrieval import RetrievalResult
from backend.app.services.embeddings.model import (
    EmbeddingModelError,
    LocalEmbeddingModel,
)
from backend.app.services.embeddings.tokenizer import (
    EmbeddingTokenizerError,
    MiniLMTokenizer,
)
from backend.app.services.vector_store.qdrant_store import QdrantStore


class SemanticSearch:
    def __init__(
        self,
        store: QdrantStore,
        model: LocalEmbeddingModel | None = None,
        tokenizer: MiniLMTokenizer | None = None,
    ) -> None:
        self.store = store
        self.model = model or LocalEmbeddingModel()
        self.tokenizer = tokenizer or MiniLMTokenizer()

    def search(
        self,
        query: str,
        top_k: int = 5,
        document_id: str | None = None,
    ) -> list[RetrievalResult]:
        if not query.strip():
            raise EmbeddingModelError("Retrieval query cannot be empty.")
        if top_k <= 0:
            raise EmbeddingModelError("top_k must be greater than zero.")
        if top_k > 100:
            raise EmbeddingModelError("top_k must not exceed 100.")

        try:
            self.tokenizer.validate_text(query)
        except EmbeddingTokenizerError as exc:
            raise EmbeddingModelError(str(exc)) from exc
        query_embedding = self.model.encode(
            [query],
            batch_size=1,
            normalize=True,
        )[0]

        query_filter = None
        if document_id:
            query_filter = Filter(
                must=[
                    FieldCondition(
                        key="document_id",
                        match=MatchValue(value=document_id),
                    )
                ]
            )

        response = self.store.client.query_points(
            collection_name=self.store.collection_name,
            query=query_embedding.tolist(),
            query_filter=query_filter,
            limit=top_k,
            with_payload=True,
        )

        results: list[RetrievalResult] = []
        for point in response.points:
            if point.payload is None:
                continue
            chunk = DocumentChunk.model_validate(point.payload)
            results.append(
                RetrievalResult(
                    chunk=chunk,
                    score=float(point.score),
                )
            )
        return results
