import csv
import json
import sys
import tempfile
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.services.embeddings.chunker import minilm_recursive_chunk
from backend.app.services.embeddings.service import EmbeddingService
from backend.app.services.retrieval.bm25 import BM25Retriever
from backend.app.services.retrieval.fusion import reciprocal_rank_fusion
from backend.app.services.retrieval.semantic import SemanticSearch
from backend.app.services.retrieval.similarity import hit_rate_at, reciprocal_rank, recall_at
from backend.app.services.vector_store.qdrant_store import QdrantStore
from backend.app.schemas.document import DocumentChunk


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def build_chunks(source_chunks: list[dict[str, object]]) -> list[DocumentChunk]:
    chunks: list[DocumentChunk] = []
    for item in source_chunks:
        generated = minilm_recursive_chunk(
            str(item["text"]),
            str(item["document_id"]),
            str(item["document_name"]),
            item["page_number"] if isinstance(item["page_number"], int) else None,
            chunk_size=220,
            chunk_overlap=40,
        )
        for chunk in generated:
            chunk.chunk_id = f"{item['chunk_id']}:{chunk.chunk_index}"
            chunks.append(chunk)
    return chunks


def relevant_ids(case: dict[str, object]) -> list[str]:
    return [
        f"{chunk_id}:0"
        for chunk_id in case["relevant_chunk_ids"]
    ]


def main() -> None:
    benchmark_path = PROJECT_ROOT / "datasets" / "retrieval_benchmark.json"
    benchmark = json.loads(benchmark_path.read_text(encoding="utf-8"))
    queries = benchmark["queries"]
    chunks = build_chunks(benchmark["chunks"])

    result_dir = PROJECT_ROOT / "results" / "day4"
    result_dir.mkdir(parents=True, exist_ok=True)
    output_rows: list[dict[str, object]] = []

    with tempfile.TemporaryDirectory() as directory:
        embedding_service = EmbeddingService(batch_size=32)
        embeddings, _ = embedding_service.generate_embeddings(chunks)
        store = QdrantStore(path=directory, collection_name="day4_hybrid_pilot")
        store.upsert_embeddings(chunks, embeddings)
        dense = SemanticSearch(
            store=store,
            model=embedding_service.model,
            tokenizer=embedding_service.tokenizer,
        )
        bm25 = BM25Retriever(k1=1.5, b=0.75)
        bm25.build_index(chunks)

        metrics: dict[str, dict[str, object]] = {}
        for strategy in ("dense", "bm25", "hybrid"):
            ranked_ids: list[list[str]] = []
            relevant: list[list[str]] = []
            dense_total = 0.0
            sparse_total = 0.0
            fusion_total = 0.0

            for case in queries:
                document_id = str(case["document_id"])
                if strategy == "dense":
                    started = time.perf_counter()
                    results = dense.search(
                        str(case["query"]),
                        top_k=20,
                        document_id=document_id,
                    )
                    dense_total += time.perf_counter() - started
                    ranking = results[:5]
                elif strategy == "bm25":
                    started = time.perf_counter()
                    results = bm25.search(
                        str(case["query"]),
                        top_k=20,
                        document_id=document_id,
                    )
                    sparse_total += time.perf_counter() - started
                    ranking = results[:5]
                else:
                    started = time.perf_counter()
                    dense_results = dense.search(
                        str(case["query"]),
                        top_k=20,
                        document_id=document_id,
                    )
                    dense_total += time.perf_counter() - started

                    started = time.perf_counter()
                    sparse_results = bm25.search(
                        str(case["query"]),
                        top_k=20,
                        document_id=document_id,
                    )
                    sparse_total += time.perf_counter() - started

                    started = time.perf_counter()
                    fused = reciprocal_rank_fusion(
                        [dense_results, sparse_results],
                        k=60,
                    )
                    fusion_total += time.perf_counter() - started
                    ranking = [
                        RetrievalView(item.chunk.chunk_id)
                        for item in fused[:5]
                    ]

                ids = [item.chunk.chunk_id for item in ranking]
                case_relevant = relevant_ids(case)
                ranked_ids.append(ids)
                relevant.append(case_relevant)
                output_rows.append({
                    "question_id": case["question_id"],
                    "retrieval_strategy": strategy,
                    "retrieved_chunk_ids": json.dumps(ids),
                    "reference_evidence": json.dumps(case_relevant),
                    "annotation_status": case["annotation_status"],
                })

            metrics[strategy] = {
                "precision_at_5": mean([
                    sum(chunk_id in refs for chunk_id in ranked[:5]) / 5
                    for ranked, refs in zip(ranked_ids, relevant)
                ]),
                "recall_at_5": mean([
                    recall_at(ranked, refs, 5)
                    for ranked, refs in zip(ranked_ids, relevant)
                ]),
                "hit_rate_at_5": mean([
                    hit_rate_at(ranked, refs, 5)
                    for ranked, refs in zip(ranked_ids, relevant)
                ]),
                "mrr": mean([
                    reciprocal_rank(ranked, refs)
                    for ranked, refs in zip(ranked_ids, relevant)
                ]),
                "dense_retrieval_latency_seconds": dense_total,
                "sparse_retrieval_latency_seconds": sparse_total,
                "fusion_latency_seconds": fusion_total,
            }
        store.close()

    payload = {
        "status": "preliminary_unverified",
        "annotation_status": benchmark["annotation_status"],
        "manual_review_required": True,
        "query_count": len(queries),
        "candidate_k": 20,
        "fusion_top_k": 15,
        "final_top_k": 5,
        "rrf_k": 60,
        "strategies": metrics,
        "per_question": output_rows,
    }
    json_path = result_dir / "hybrid_retrieval_pilot.json"
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    csv_path = result_dir / "hybrid_retrieval_pilot.csv"
    fieldnames = list(output_rows[0].keys()) if output_rows else []
    with csv_path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(output_rows)

    print(json.dumps(payload["strategies"], indent=2))
    print(f"Saved {json_path}")
    print(f"Saved {csv_path}")


class RetrievalView:
    def __init__(self, chunk_id: str) -> None:
        self.chunk = type("Chunk", (), {"chunk_id": chunk_id})()


if __name__ == "__main__":
    main()
