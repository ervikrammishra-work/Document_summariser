import time

from pydantic import BaseModel

from backend.app.schemas.retrieval import (
    FusedRetrievalResult,
    RetrievalResult,
)
from backend.app.services.retrieval.bm25 import BM25Retriever
from backend.app.services.retrieval.fusion import reciprocal_rank_fusion
from backend.app.services.retrieval.semantic import SemanticSearch
from backend.app.services.vector_store.qdrant_store import QdrantStore


class HybridRetrievalError(RuntimeError):
    pass


class HybridRetrievalResponse(BaseModel):
    strategy: str
    results: list[FusedRetrievalResult | RetrievalResult]
    dense_results: list[RetrievalResult] = []
    sparse_results: list[RetrievalResult] = []
    dense_retrieval_latency: float = 0.0
    sparse_retrieval_latency: float = 0.0
    fusion_latency: float = 0.0
    total_retrieval_latency: float = 0.0
    dense_error: str | None = None
    sparse_error: str | None = None
    reranking_applied: bool = False


class HybridRetriever:
    def __init__(
        self,
        semantic_search: SemanticSearch,
        bm25_retriever: BM25Retriever,
        store: QdrantStore | None = None,
        rrf_k: int = 60,
    ) -> None:
        self.semantic_search = semantic_search
        self.bm25_retriever = bm25_retriever
        self.store = store
        self.rrf_k = rrf_k
        self._synchronized_store: str | None = None

    def synchronize_index(self) -> bool:
        if self.store is None:
            return False
        identity = f"{self.store.path}:{self.store.collection_name}"
        if identity == self._synchronized_store:
            return False
        chunks = self.store.scroll_chunks()
        changed = self.bm25_retriever.synchronize_if_changed(chunks)
        self._synchronized_store = identity
        return changed

    def search(
        self,
        query: str,
        top_k: int = 5,
        dense_candidate_k: int = 20,
        sparse_candidate_k: int = 20,
        fusion_top_k: int = 15,
        document_id: str | None = None,
        document_ids: list[str] | None = None,
        strategy: str = "hybrid",
    ) -> HybridRetrievalResponse:
        started = time.perf_counter()
        if not query.strip():
            raise ValueError("Query cannot be empty.")
        if top_k <= 0:
            raise ValueError("top_k must be greater than zero.")
        if dense_candidate_k <= 0 or sparse_candidate_k <= 0 or fusion_top_k <= 0:
            raise ValueError("Candidate and fusion limits must be greater than zero.")

        selected_ids = list(
            dict.fromkeys(
                document_ids
                or ([] if document_id is None else [document_id])
            )
        )
        dense_results: list[RetrievalResult] = []
        sparse_results: list[RetrievalResult] = []
        dense_error: str | None = None
        sparse_error: str | None = None

        if strategy in {"dense", "hybrid", "hybrid_reranked"}:
            dense_started = time.perf_counter()
            try:
                dense_results = self.semantic_search.search(
                    query=query,
                    top_k=dense_candidate_k,
                    document_ids=selected_ids or None,
                )
            except Exception as exc:
                dense_error = f"{type(exc).__name__}: {exc}"
            dense_latency = time.perf_counter() - dense_started
        else:
            dense_latency = 0.0

        if strategy in {"bm25", "hybrid", "hybrid_reranked"}:
            self.synchronize_index()
            sparse_started = time.perf_counter()
            try:
                sparse_results = self.bm25_retriever.search(
                    query=query,
                    top_k=sparse_candidate_k,
                    document_ids=selected_ids or None,
                )
            except Exception as exc:
                sparse_error = f"{type(exc).__name__}: {exc}"
            sparse_latency = time.perf_counter() - sparse_started
        else:
            sparse_latency = 0.0

        if dense_error or sparse_error:
            if strategy == "dense" and dense_error:
                raise HybridRetrievalError(f"Dense retriever failed: {dense_error}")
            if strategy == "bm25" and sparse_error:
                raise HybridRetrievalError(f"BM25 retriever failed: {sparse_error}")
            if dense_error and not sparse_error:
                raise HybridRetrievalError(f"Dense retriever failed: {dense_error}")
            if sparse_error and not dense_error:
                raise HybridRetrievalError(f"BM25 retriever failed: {sparse_error}")
            raise HybridRetrievalError(
                "Hybrid retrieval failed; "
                + "; ".join(
                    error
                    for error in (
                        f"dense retriever: {dense_error}" if dense_error else None,
                        f"sparse retriever: {sparse_error}" if sparse_error else None,
                    )
                    if error
                )
            )

        fusion_started = time.perf_counter()
        if strategy == "dense":
            fused = [
                FusedRetrievalResult(
                    chunk=item.chunk,
                    fused_score=item.score,
                    dense_rank=index,
                    dense_score=item.score,
                )
                for index, item in enumerate(dense_results, start=1)
            ]
        elif strategy == "bm25":
            fused = [
                FusedRetrievalResult(
                    chunk=item.chunk,
                    fused_score=item.score,
                    sparse_rank=index,
                    sparse_score=item.score,
                )
                for index, item in enumerate(sparse_results, start=1)
            ]
        else:
            fused = reciprocal_rank_fusion(
                [dense_results, sparse_results],
                k=self.rrf_k,
            )
            fused = fused[:fusion_top_k]
        fusion_latency = time.perf_counter() - fusion_started

        final_results = fused[:top_k]
        return HybridRetrievalResponse(
            strategy=strategy,
            results=final_results,
            dense_results=dense_results,
            sparse_results=sparse_results,
            dense_retrieval_latency=dense_latency,
            sparse_retrieval_latency=sparse_latency,
            fusion_latency=fusion_latency,
            total_retrieval_latency=time.perf_counter() - started,
            dense_error=dense_error,
            sparse_error=sparse_error,
            reranking_applied=False,
        )

    retrieve = search
