from qdrant_client.models import FieldCondition, Filter, MatchAny, MatchValue
import time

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
        self.last_query_embedding_latency = 0.0
        self.last_retrieval_latency = 0.0

    def search(
        self,
        query: str,
        top_k: int = 5,
        document_id: str | None = None,
        document_ids: list[str] | None = None,
        score_threshold: float | None = None,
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
        embedding_started = time.perf_counter()
        query_embedding = self.model.encode(
            [query],
            batch_size=1,
            normalize=True,
        )[0]
        self.last_query_embedding_latency = time.perf_counter() - embedding_started

        query_filter = None
        selected_ids = list(dict.fromkeys(document_ids or ([] if document_id is None else [document_id])))
        if len(selected_ids) == 1:
            query_filter = Filter(
                must=[
                    FieldCondition(
                        key="document_id",
                        match=MatchValue(value=selected_ids[0]),
                    )
                ]
            )
        elif len(selected_ids) > 1:
            query_filter = Filter(
                must=[
                    FieldCondition(
                        key="document_id",
                        match=MatchAny(any=selected_ids),
                    )
                ]
            )

        retrieval_started = time.perf_counter()
        response = self.store.client.query_points(
            collection_name=self.store.collection_name,
            query=query_embedding.tolist(),
            query_filter=query_filter,
            limit=top_k,
            with_payload=True,
        )
        self.last_retrieval_latency = time.perf_counter() - retrieval_started

        results: list[RetrievalResult] = []
        for point in response.points:
            if point.payload is None:
                continue
            if score_threshold is not None and float(point.score) < score_threshold:
                continue
            chunk = DocumentChunk.model_validate(point.payload)
            results.append(
                RetrievalResult(
                    chunk=chunk,
                    score=float(point.score),
                )
            )
        return results
