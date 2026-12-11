import csv
import json
import sys
import tempfile
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.schemas.document import DocumentChunk
from backend.app.services.embeddings.chunker import minilm_recursive_chunk
from backend.app.services.embeddings.service import EmbeddingService
from backend.app.services.retrieval.semantic import SemanticSearch
from backend.app.services.retrieval.similarity import (
    hit_rate_at,
    precision_at,
    reciprocal_rank,
    recall_at,
)
from backend.app.services.vector_store.qdrant_store import QdrantStore


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def aggregate_metrics(
    ranked_results: list[list[str]],
    relevant_results: list[list[str]],
    k_values: list[int],
) -> dict[str, object]:
    aggregate: dict[str, object] = {}
    for k in k_values:
        aggregate[f"precision_at_{k}"] = mean([
            precision_at(ranked, relevant, k)
            for ranked, relevant in zip(ranked_results, relevant_results)
        ])
        aggregate[f"recall_at_{k}"] = mean([
            recall_at(ranked, relevant, k)
            for ranked, relevant in zip(ranked_results, relevant_results)
        ])
        aggregate[f"hit_rate_at_{k}"] = mean([
            hit_rate_at(ranked, relevant, k)
            for ranked, relevant in zip(ranked_results, relevant_results)
        ])
    aggregate["mrr"] = mean([
        reciprocal_rank(ranked, relevant)
        for ranked, relevant in zip(ranked_results, relevant_results)
    ])
    return aggregate


def build_chunks(
    texts: list[dict[str, object]],
    chunk_size: int,
    chunk_overlap: int,
) -> list[DocumentChunk]:
    chunks: list[DocumentChunk] = []
    for item in texts:
        source_chunks = minilm_recursive_chunk(
            str(item["text"]),
            str(item["document_id"]),
            str(item["document_name"]),
            item["page_number"] if isinstance(item["page_number"], int) else None,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
        for chunk in source_chunks:
            chunk.chunk_id = f"{item['chunk_id']}:{chunk.chunk_index}"
            chunks.append(chunk)
    return chunks


def simple_keyword_search(
    query: str,
    chunks: list[DocumentChunk],
    top_k: int,
    document_id: str | None = None,
) -> list[str]:
    query_terms = set(query.lower().replace("?", "").replace("@", "").split())
    ranked: list[tuple[int, str]] = []
    for chunk in chunks:
        if document_id and chunk.document_id != document_id:
            continue
        chunk_terms = set(chunk.text.lower().replace("?", "").replace(",", "").split())
        score = len(query_terms.intersection(chunk_terms))
        ranked.append((score, chunk.chunk_id))
    ranked.sort(key=lambda item: (-item[0], item[1]))
    return [chunk_id for _, chunk_id in ranked[:top_k]]


def main() -> None:
    benchmark_path = PROJECT_ROOT / "datasets" / "retrieval_benchmark.json"
    benchmark = json.loads(benchmark_path.read_text(encoding="utf-8"))
    source_chunks = benchmark["chunks"]
    queries = benchmark["queries"]
    service = EmbeddingService(batch_size=32)

    result_dir = PROJECT_ROOT / "results" / "day2"
    result_dir.mkdir(parents=True, exist_ok=True)
    overall: dict[str, object] = {
        "status": "preliminary_unverified",
        "annotation_status": benchmark["annotation_status"],
        "manual_review_required": True,
        "model_name": service.model.model_name,
        "embedding_dimension": service.model.dimension,
        "query_count": len(queries),
        "experiments": {},
        "timings": {},
    }

    with tempfile.TemporaryDirectory() as temporary_directory:
        top_chunks = build_chunks(source_chunks, chunk_size=220, chunk_overlap=40)
        started = time.perf_counter()
        embeddings, _ = service.generate_embeddings(top_chunks)
        embedding_latency = time.perf_counter() - started
        started = time.perf_counter()
        store = QdrantStore(
            path=temporary_directory,
            collection_name="day2_benchmark",
        )
        indexed_count = store.upsert_embeddings(top_chunks, embeddings)
        index_construction_latency = time.perf_counter() - started
        search = SemanticSearch(store=store, model=service.model, tokenizer=service.tokenizer)

        top_k_results: dict[str, object] = {}
        for top_k in (1, 3, 5, 10):
            ranked_ids: list[list[str]] = []
            relevant_ids: list[list[str]] = []
            retrieval_started = time.perf_counter()
            for case in queries:
                results = search.search(
                    case["query"],
                    top_k=top_k,
                    document_id=case["document_id"],
                )
                ranked_ids.append([result.chunk.chunk_id for result in results])
                relevant_ids.append([
                    f"{chunk_id}:{chunk_index}"
                    for chunk_id in case["relevant_chunk_ids"]
                    for chunk_index in (0,)
                ])
            retrieval_latency = time.perf_counter() - retrieval_started
            top_k_results[str(top_k)] = {
                **aggregate_metrics(ranked_ids, relevant_ids, [top_k]),
                "retrieval_latency_seconds": retrieval_latency,
            }
        overall["experiments"]["top_k_filtered"] = top_k_results

        chunk_results: dict[str, object] = {}
        for chunk_size in (64, 128, 220):
            with tempfile.TemporaryDirectory() as size_directory:
                chunks = build_chunks(source_chunks, chunk_size=chunk_size, chunk_overlap=20)
                started = time.perf_counter()
                embeddings, _ = service.generate_embeddings(chunks)
                embedding_latency_size = time.perf_counter() - started
                store_size = QdrantStore(path=size_directory, collection_name=f"size_{chunk_size}")
                started = time.perf_counter()
                count = store_size.upsert_embeddings(chunks, embeddings)
                index_latency = time.perf_counter() - started
                size_search = SemanticSearch(
                    store=store_size,
                    model=service.model,
                    tokenizer=service.tokenizer,
                )
                ranked_ids = []
                relevant_ids = []
                started = time.perf_counter()
                for case in queries:
                    results = size_search.search(case["query"], top_k=5, document_id=case["document_id"])
                    ranked_ids.append([result.chunk.chunk_id for result in results])
                    relevant_ids.append([f"{chunk_id}:0" for chunk_id in case["relevant_chunk_ids"]])
                retrieval_latency = time.perf_counter() - started
                chunk_results[str(chunk_size)] = {
                    **aggregate_metrics(ranked_ids, relevant_ids, [1, 3, 5]),
                    "indexed_chunks": count,
                    "embedding_latency_seconds": embedding_latency_size,
                    "index_construction_seconds": index_latency,
                    "retrieval_latency_seconds": retrieval_latency,
                }
                store_size.close()
        overall["experiments"]["chunk_size_filtered"] = chunk_results

        overlap_results: dict[str, object] = {}
        for chunk_overlap in (0, 20, 40):
            with tempfile.TemporaryDirectory() as overlap_directory:
                chunks = build_chunks(source_chunks, chunk_size=220, chunk_overlap=chunk_overlap)
                embeddings, _ = service.generate_embeddings(chunks)
                store_overlap = QdrantStore(path=overlap_directory, collection_name=f"overlap_{chunk_overlap}")
                count = store_overlap.upsert_embeddings(chunks, embeddings)
                overlap_search = SemanticSearch(
                    store=store_overlap,
                    model=service.model,
                    tokenizer=service.tokenizer,
                )
                ranked_ids = []
                relevant_ids = []
                started = time.perf_counter()
                for case in queries:
                    results = overlap_search.search(case["query"], top_k=5, document_id=case["document_id"])
                    ranked_ids.append([result.chunk.chunk_id for result in results])
                    relevant_ids.append([f"{chunk_id}:0" for chunk_id in case["relevant_chunk_ids"]])
                retrieval_latency = time.perf_counter() - started
                overlap_results[str(chunk_overlap)] = {
                    **aggregate_metrics(ranked_ids, relevant_ids, [1, 3, 5]),
                    "indexed_chunks": count,
                    "retrieval_latency_seconds": retrieval_latency,
                }
                store_overlap.close()
        overall["experiments"]["chunk_overlap_filtered"] = overlap_results

        keyword_filtered = []
        keyword_all = []
        semantic_filtered = []
        semantic_all = []
        keyword_ranked_filtered = []
        keyword_ranked_all = []
        semantic_ranked_filtered = []
        semantic_ranked_all = []
        relevant_ranked = []

        started = time.perf_counter()
        for case in queries:
            relevant = [f"{chunk_id}:0" for chunk_id in case["relevant_chunk_ids"]]
            relevant_ranked.append(relevant)
            keyword_ranked_filtered.append(simple_keyword_search(
                case["query"], top_chunks, 5, case["document_id"]
            ))
            keyword_ranked_all.append(simple_keyword_search(case["query"], top_chunks, 5))
            filtered = search.search(case["query"], top_k=5, document_id=case["document_id"])
            unfiltered = search.search(case["query"], top_k=5)
            semantic_ranked_filtered.append([result.chunk.chunk_id for result in filtered])
            semantic_ranked_all.append([result.chunk.chunk_id for result in unfiltered])
        strategy_latency = time.perf_counter() - started

        overall["experiments"]["strategy_comparison"] = {
            "keyword_filtered": aggregate_metrics(keyword_ranked_filtered, relevant_ranked, [1, 3, 5]),
            "keyword_all_documents": aggregate_metrics(keyword_ranked_all, relevant_ranked, [1, 3, 5]),
            "semantic_filtered": aggregate_metrics(semantic_ranked_filtered, relevant_ranked, [1, 3, 5]),
            "semantic_all_documents": aggregate_metrics(semantic_ranked_all, relevant_ranked, [1, 3, 5]),
            "retrieval_latency_seconds": strategy_latency,
        }

        overall["timings"] = {
            "embedding_generation_seconds": embedding_latency,
            "index_construction_seconds": index_construction_latency,
            "indexed_chunks": indexed_count,
        }
        store.close()

    json_path = result_dir / "retrieval_comparative_preliminary.json"
    csv_path = result_dir / "retrieval_comparative_preliminary.csv"
    json_path.write_text(json.dumps(overall, indent=2), encoding="utf-8")

    rows = []
    for experiment_name, experiment in overall["experiments"].items():
        if experiment_name in {"top_k_filtered", "chunk_size_filtered", "chunk_overlap_filtered"}:
            for configuration, metrics in experiment.items():
                row = {"experiment": experiment_name, "configuration": configuration}
                row.update(metrics)
                rows.append(row)
    if rows:
        with csv_path.open("w", encoding="utf-8", newline="") as csv_file:
            fieldnames = list(dict.fromkeys(
                key
                for row in rows
                for key in row
            ))
            writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)

    print(json.dumps(overall, indent=2))
    print(f"Results saved to {json_path}")
    print(f"CSV results saved to {csv_path}")


if __name__ == "__main__":
    main()
