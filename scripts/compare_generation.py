"""Compare baseline and RAG generation for an uploaded document."""

import csv
import json
import time
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.services.generation.baseline import run_baseline
from backend.app.services.generation.rag_pipeline import RAGPipeline
from backend.app.services.generation.metrics import exact_match, token_f1, mean, percentile
from backend.app.services.generation.llm_client import LLMError
from backend.app.services.retrieval.semantic import SemanticSearch
from backend.app.services.vector_store.instance import get_qdrant_store
from backend.app.services.ingestion.pipeline import IngestionPipeline


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--question")
    parser.add_argument("--document-id")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    benchmark_path = PROJECT_ROOT / "datasets" / "generation_benchmark.json"
    benchmark = json.loads(benchmark_path.read_text(encoding="utf-8"))
    output_dir = PROJECT_ROOT / "results" / "day3"
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "generation_comparison.json"
    csv_path = output_dir / "generation_comparison.csv"
    existing: dict[str, dict] = {}
    if args.resume and json_path.is_file():
        saved = json.loads(json_path.read_text(encoding="utf-8"))
        existing = {
            row["id"]: row
            for row in saved.get("cases", [])
            if not row["baseline"]["api_failure"] and not row["rag"]["api_failure"]
        }

    cases = benchmark["cases"]
    if args.question:
        cases = [dict(id="manual", category="manual", question=args.question,
                      reference_answer="", supporting_evidence="", answerable=True)]

    search = SemanticSearch(get_qdrant_store())
    pipeline = IngestionPipeline(PROJECT_ROOT / "data" / "processed")
    documents_by_name = {
        item["document_name"]: item["document_id"]
        for item in pipeline.list_documents()
        if "document_name" in item and "document_id" in item
    }
    scope_names = benchmark.get("document_scope", {})
    rows: list[dict] = []
    for case in cases:
        case_id = case["id"]
        if case_id in existing:
            rows.append(existing[case_id])
            continue
        question = case["question"]
        baseline_row: dict
        rag_row: dict
        try:
            baseline = run_baseline(question)
            baseline_row = {
                "answer": baseline.answer,
                "latency": baseline.total_latency,
                "tokens": baseline.token_usage.total_tokens,
                "api_failure": False,
            }
        except LLMError as exc:
            baseline_row = {
                "answer": "",
                "latency": 0.0,
                "tokens": None,
                "api_failure": True,
                "error": type(exc).__name__,
            }

        try:
            scoped_names = scope_names.get(case["category"], [])
            scoped_ids = [
                documents_by_name[name]
                for name in scoped_names
                if name in documents_by_name
            ]
            rag = RAGPipeline(search).answer(
                question,
                document_ids=scoped_ids or ([args.document_id] if args.document_id else None),
            )
            rag_row = {
                "answer": rag.answer,
                "status": rag.status.value,
                "latency": rag.total_latency,
                "tokens": rag.token_usage.total_tokens,
                "citation_valid": not rag.validation_failed,
                "citation_count": len(rag.validated_citations),
                "api_failure": False,
            }
        except LLMError as exc:
            rag_row = {
                "answer": "",
                "status": "api_failure",
                "latency": 0.0,
                "tokens": None,
                "citation_valid": False,
                "citation_count": 0,
                "api_failure": True,
                "error": type(exc).__name__,
            }

        reference = case["reference_answer"]
        row = {
            "id": case_id,
            "category": case["category"],
            "document_scope": scope_names.get(case["category"], []),
            "question": question,
            "reference_answer": reference,
            "answerable": case["answerable"],
            "baseline": baseline_row,
            "rag": rag_row,
            "baseline_exact_match": exact_match(baseline_row["answer"], reference) if reference else None,
            "baseline_token_f1": token_f1(baseline_row["answer"], reference) if reference else None,
            "rag_exact_match": exact_match(rag_row["answer"], reference) if reference else None,
            "rag_token_f1": token_f1(rag_row["answer"], reference) if reference else None,
        }
        rows.append(row)
        existing[case_id] = row
        json_path.write_text(
            json.dumps({"annotation_status": benchmark.get("annotation_status"), "cases": rows}, indent=2),
            encoding="utf-8",
        )
        time.sleep(10.2)

    baseline_latencies = [r["baseline"]["latency"] for r in rows if not r["baseline"]["api_failure"]]
    rag_latencies = [r["rag"]["latency"] for r in rows if not r["rag"]["api_failure"]]
    baseline_failures = sum(r["baseline"]["api_failure"] for r in rows)
    rag_failures = sum(r["rag"]["api_failure"] for r in rows)
    baseline_tokens = sum(
        r["baseline"]["tokens"] or 0
        for r in rows
        if not r["baseline"]["api_failure"]
    )
    rag_tokens = sum(
        r["rag"]["tokens"] or 0
        for r in rows
        if not r["rag"]["api_failure"]
    )
    rag_success_rows = [r for r in rows if not r["rag"]["api_failure"]]
    unanswerable_rows = [r for r in rag_success_rows if not r["answerable"]]
    answerable_rows = [r for r in rag_success_rows if r["answerable"]]
    correct_refusals = sum(
        r["rag"]["status"] in {"insufficient_evidence", "clarification_required"}
        for r in unanswerable_rows
    )
    false_refusals = sum(
        r["rag"]["status"] in {"insufficient_evidence", "clarification_required"}
        for r in answerable_rows
    )
    baseline_exact_values = [
        r["baseline_exact_match"]
        for r in rows
        if not r["baseline"]["api_failure"] and r["baseline_exact_match"] is not None
    ]
    rag_exact_values = [
        r["rag_exact_match"]
        for r in rows
        if not r["rag"]["api_failure"] and r["rag_exact_match"] is not None
    ]
    baseline_f1_values = [
        r["baseline_token_f1"]
        for r in rows
        if not r["baseline"]["api_failure"] and r["baseline_token_f1"] is not None
    ]
    rag_f1_values = [
        r["rag_token_f1"]
        for r in rows
        if not r["rag"]["api_failure"] and r["rag_token_f1"] is not None
    ]
    summary = {
        "baseline": {
            "mean_latency": mean(baseline_latencies),
            "p95_latency": percentile(baseline_latencies, 95),
            "api_failure_rate": baseline_failures / len(rows) if rows else 0.0,
            "citation_validity_rate": None,
            "token_consumption": baseline_tokens,
            "exact_match": mean(baseline_exact_values),
            "token_f1": mean(baseline_f1_values),
        },
        "rag": {
            "mean_latency": mean(rag_latencies),
            "p95_latency": percentile(rag_latencies, 95),
            "api_failure_rate": rag_failures / len(rows) if rows else 0.0,
            "correct_refusal_rate": (
                correct_refusals / len(unanswerable_rows)
                if unanswerable_rows else None
            ),
            "false_refusal_rate": (
                false_refusals / len(answerable_rows)
                if answerable_rows else None
            ),
            "token_consumption": rag_tokens,
            "citation_validity_rate": (
                sum(r["rag"]["citation_valid"] for r in rows if not r["rag"]["api_failure"])
                / sum(not r["rag"]["api_failure"] for r in rows)
                if any(not r["rag"]["api_failure"] for r in rows) else None
            ),
            "exact_match": mean(rag_exact_values),
            "token_f1": mean(rag_f1_values),
        },
    }
    payload = {
        "annotation_status": benchmark.get("annotation_status"),
        "summary": summary,
        "cases": rows,
    }
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    fieldnames = ["id", "category", "document_scope", "question", "answerable", "baseline_answer", "rag_answer",
                  "baseline_exact_match", "baseline_token_f1", "rag_exact_match", "rag_token_f1",
                  "rag_status", "rag_citation_valid", "rag_citation_count",
                  "baseline_latency", "rag_latency", "baseline_api_failure", "rag_api_failure"]
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({
                "id": row["id"],
                "category": row["category"],
                "document_scope": ";".join(row["document_scope"]),
                "question": row["question"],
                "answerable": row["answerable"],
                "baseline_answer": row["baseline"]["answer"],
                "rag_answer": row["rag"]["answer"],
                "baseline_exact_match": row["baseline_exact_match"],
                "baseline_token_f1": row["baseline_token_f1"],
                "rag_exact_match": row["rag_exact_match"],
                "rag_token_f1": row["rag_token_f1"],
                "rag_status": row["rag"]["status"],
                "rag_citation_valid": row["rag"]["citation_valid"],
                "rag_citation_count": row["rag"]["citation_count"],
                "baseline_latency": row["baseline"]["latency"],
                "rag_latency": row["rag"]["latency"],
                "baseline_api_failure": row["baseline"]["api_failure"],
                "rag_api_failure": row["rag"]["api_failure"],
            })
    print(json.dumps(payload["summary"], indent=2))


if __name__ == "__main__":
    main()
